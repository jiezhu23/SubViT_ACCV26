"""
SubViT training for fine-grained Generalized Category Discovery (GCD).

    Stage 1 (--stage 1): fine-tune the last ViT blocks with the SelEx objective on ATS token sequences, where the
                         subdivided patches come from the attention map of a randomly sampled head.
    Stage 2 (--stage 2): freeze the Stage-1 ViT (--warmup_model_dir) and train the lightweight router to predict the
                         distance-selected attention map, so that inference needs a single ViT forward pass.

After training, the best and the last checkpoints are evaluated with SS-k-means (methods/clustering/evaluate.py).
"""
import os
import sys
import math
import argparse
import subprocess
import warnings
from copy import deepcopy

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim import SGD, AdamW, lr_scheduler
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from sklearn.cluster import KMeans
from tqdm import tqdm
from matplotlib import pyplot as plt
from kmeans_pytorch import kmeans

from config import exp_root
from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits
from models import get_vit_module, load_dino_backbone, init_subvit_wrapper
from methods.clustering.faster_mix_k_means_pytorch import K_Means as SemiSupKMeans
from project_utils.general_utils import init_experiment, get_mean_lr, str2bool, AverageMeter
from project_utils.cluster_and_log_utils import log_accs_from_preds

warnings.filterwarnings("ignore")
device = torch.device('cuda:0')


class LabelSmoothingLoss(torch.nn.Module):
    """Cross-entropy with targets smoothed towards `similarity` (SelEx unsupervised self-expertise loss)."""
    def __init__(self, epsilon=0.1, num_classes=2):
        super(LabelSmoothingLoss, self).__init__()
        self.epsilon = epsilon
        self.num_classes = num_classes

    def forward(self, input, target, similarity, smoothing=0.5):
        target_smooth = F.one_hot(target, input.size(1)).float() * (1 - smoothing) + smoothing * similarity
        return torch.nn.CrossEntropyLoss()(input, target_smooth)


class SupConLoss(torch.nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR
    From: https://github.com/HobbitLong/SupContrast"""
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None, is_code=False):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf
        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """

        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        if is_code:
            dist = torch.cdist(anchor_feature, contrast_feature)
            dist = -dist / (dist.sum(dim=1) + 1e-10)
        else:
            dist = -torch.cdist(anchor_feature, contrast_feature)

        anchor_dot_contrast = torch.div(dist, self.temperature)

        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


class ContrastiveLearningViewGenerator(object):
    """Take two random crops of one image as the query and key."""

    def __init__(self, base_transform, n_views=2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transform(x) for i in range(self.n_views)]


def info_nce_logits(features, confusion_factor, args, is_code=False):

    b_ = 0.5 * int(features.size(0))
    labels = torch.cat([torch.arange(b_) for i in range(args.n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    labels = labels.to(device)

    features = F.normalize(features, dim=1)
    if is_code:
        dist = torch.cdist(features, features, p=2)
        similarity_matrix = -dist / (dist.sum(dim=1) + 1e-10)
    else:
        similarity_matrix = -torch.cdist(features, features)

    # discard the main diagonal from both: labels and similarities matrix
    mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)
    labels = labels[~mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)

    confusion_factor = confusion_factor[~mask].view(confusion_factor.shape[0], -1)

    # select and combine multiple positives
    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
    pos_confs = confusion_factor[labels.bool()].view(confusion_factor.shape[0], -1)

    # select only the negatives
    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)
    neg_confs = confusion_factor[~labels.bool()].view(confusion_factor.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)
    log_confs = torch.cat([pos_confs, neg_confs], dim=1)

    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device)

    logits = logits / args.temperature
    return logits, labels, log_confs


def save_checkpoint(wrapper, model_path, suffix=''):
    """Save the ViT, projection head and patcher (incl. router) as model{suffix}.pt, model_proj_head{suffix}.pt, ..."""
    torch.save(wrapper.model.state_dict(), model_path[:-3] + f'{suffix}.pt')
    torch.save(wrapper.projection_head.state_dict(), model_path[:-3] + f'_proj_head{suffix}.pt')
    torch.save(wrapper.patch_embed.state_dict(), model_path[:-3] + f'_patch_embed{suffix}.pt')
    print("model saved to {}.".format(model_path[:-3] + f'{suffix}.pt'))


def train_stage1(wrapper, train_loader, test_loader, unlabelled_train_loader, merge_train_loader, args):
    """Stage 1: SelEx fine-tuning of the last ViT blocks on ATS token sequences (random attention head)."""

    optimizer = SGD([p for p in wrapper.parameters() if p.requires_grad],
                    lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 1e-3,
    )

    sup_con_crit = SupConLoss()
    best_epoch = 0
    strategy = args.strategy
    cluster_momentum = args.cluster_momentum

    best_stats = []
    Total_loss = []
    Contrastive_loss = []

    accuracy_old = []
    accuracy_new = []
    accuracy_all = []

    best_test_acc_lab = 0
    best_all_acc_test, best_all_acc_test_epoch = 0, 0
    best_all_acc_test_v2, best_all_acc_test_v2_epoch = 0, 0
    best_new_acc_test_v2, best_new_acc_test_v2_epoch = 0, 0
    unsupervised_smoothing = args.unsupervised_smoothing
    train_report_interval = args.train_report_interval
    prototype_extraction_interval = args.prototype_extraction_interval
    Distance = args.distance

    for epoch in range(args.epochs):
        loss_record = AverageMeter()
        train_acc_record = AverageMeter()
        loss_cons_record = AverageMeter()

        # Hierarchical prototypes from (semi-supervised) k-means on the training set
        with torch.no_grad():
            if epoch % prototype_extraction_interval == 0:
                uq_index, all_preds, cluster_protos_list, preds_ind_list, metrics = \
                    extract_labeled_protos(wrapper, merge_train_loader, args=args)
                for i in range(len(preds_ind_list)):
                    preds_ind_list[i] = preds_ind_list[i].to(device).long()
                    cluster_protos_list[i] = cluster_protos_list[i].to(device)
                    if Distance == 'cosine':
                        cluster_protos_list[i] = cluster_protos_list[i] / torch.norm(cluster_protos_list[i], dim=1).unsqueeze(1)

                cluster_distances_list = []
                cluster_radius_list = []
                for i in range(len(preds_ind_list)):
                    if Distance == 'euclidean':
                        cluster_distances = torch.cdist(cluster_protos_list[i], cluster_protos_list[i])
                    else:
                        cluster_distances = torch.matmul(cluster_protos_list[i], cluster_protos_list[i].T)

                    cluster_distances_list.append(cluster_distances.clone())
                    cluster_radius = \
                    (cluster_distances + torch.eye(cluster_distances.shape[0]).to(device) * cluster_distances.max()).min(dim=1)[0] / 2
                    cluster_radius_list.append(cluster_radius.clone())

        wrapper.train()

        for batch_idx, batch in enumerate(tqdm(train_loader)):

            images, class_labels, uq_idxs, mask_lab = batch
            mask_lab = mask_lab[:, 0]

            class_labels, mask_lab = class_labels.to(device), mask_lab.to(device).bool()
            images = torch.cat(images, dim=0).to(device)

            features = wrapper(images)

            # Pass features through projection head
            features_1, features_2 = features.detach().chunk(2)
            all_features = torch.cat([features_1, features_2], dim=0)
            features = wrapper.projection_head(features)
            # L2-normalize features
            features = torch.nn.functional.normalize(features, dim=-1)
            with torch.no_grad():

                confusion_factor = 0
                if Distance == 'euclidean':
                    pair_dist = torch.cdist(all_features, all_features)
                else:
                    normalized_feats = all_features / torch.norm(all_features.unsqueeze(1))
                    pair_dist = torch.matmul(normalized_feats, normalized_feats.T)

                n_labeled = args.num_labeled_classes
                n_unlabeled = args.num_unlabeled_classes

                for i in range(len(preds_ind_list)):
                    cluster_labels = (preds_ind_list[i][np.argsort(uq_index)[uq_idxs]]).clone()
                    cluster_indexer = F.one_hot(cluster_labels.long(), n_labeled + n_unlabeled).float().T
                    n_labeled = max(int(n_labeled / 2), 1)
                    n_unlabeled = max(int(n_unlabeled / 2), 1)

                    cluster_indexer = torch.cat([cluster_indexer, cluster_indexer], dim=1)
                    n_samples = torch.sum(cluster_indexer, dim=1).unsqueeze(1)
                    n_samples[n_samples == 0] = 1

                    if Distance == 'euclidean':
                        distance = torch.cdist(all_features, cluster_protos_list[i].float())
                    else:
                        normalized_feats = all_features / torch.norm(all_features.unsqueeze(1))
                        distance = torch.matmul(normalized_feats, cluster_protos_list[i].float().T)

                    cluster_radius_list[i] = (cluster_indexer * distance.T).sum(dim=1) / n_samples.squeeze() \
                                             * (1 - cluster_momentum) + cluster_radius_list[i] * cluster_momentum

                    cluster_labels = torch.cat([cluster_labels, cluster_labels])
                    if Distance == 'euclidean':
                        if strategy == 'zero_one':
                            confusion_factor += (pair_dist > 2 * cluster_radius_list[i][cluster_labels]).float() / 2 ** i
                        elif strategy == 'pair_dist':
                            confusion_factor += pair_dist / 2 ** i
                        elif strategy == 'pair_cluster':
                            confusion_factor += distance[:, cluster_labels] / 2 ** i
                    else:
                        if strategy == 'zero_one':
                            confusion_factor += (pair_dist < distance[:, cluster_labels] / 2).float() / 2 ** i
                        elif strategy == 'pair_dist':
                            confusion_factor += -pair_dist / 2 ** i
                        elif strategy == 'pair_cluster':
                            confusion_factor += -distance[:, cluster_labels] / 2 ** i

            # Choose which instances to run the contrastive loss on
            if args.contrast_unlabel_only:
                # Contrastive loss only on unlabelled instances
                f1, f2 = [f[~mask_lab] for f in features.chunk(2)]
                con_feats = torch.cat([f1, f2], dim=0)
            else:
                # Contrastive loss for all examples
                con_feats = features
            confusion_factor = (confusion_factor - confusion_factor.min()) / (
                        confusion_factor.max() - confusion_factor.min() + 0.0000001)
            confusion_factor = confusion_factor / confusion_factor.sum(dim=1)

            contrastive_logits, contrastive_labels, similarity = info_nce_logits(features=con_feats, confusion_factor=confusion_factor, args=args)
            contrastive_loss = LabelSmoothingLoss()(contrastive_logits, contrastive_labels, similarity, unsupervised_smoothing)

            f1n, f2n = features.chunk(2)
            semisup_con_feats = torch.cat([f1n.unsqueeze(1), f2n.unsqueeze(1)], dim=1)
            # Supervised contrastive loss
            f1, f2 = [f[mask_lab] for f in features.chunk(2)]
            sup_con_feats = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
            sup_con_labels = class_labels[mask_lab]
            sup_con_loss = sup_con_crit(sup_con_feats, labels=sup_con_labels)
            # Semi-supervised contrastive loss on the hierarchical pseudo-labels with nested feature dimensions
            dimension = semisup_con_feats.shape[-1]
            for i in range(len(preds_ind_list)):
                sup_con_loss += sup_con_crit(semisup_con_feats[:, :, :int(dimension / 2 ** (i + 1))],
                                             labels=preds_ind_list[i][np.argsort(uq_index)[uq_idxs]]) / 2 ** (i + 1)

            # Total loss
            loss = (1 - args.sup_con_weight) * contrastive_loss + args.sup_con_weight * sup_con_loss / 2

            # Train acc
            _, pred = contrastive_logits.max(1)
            acc = (pred == contrastive_labels).float().mean().item()
            train_acc_record.update(acc, pred.size(0))

            loss_cons_record.update(loss.item(), class_labels.size(0))
            loss_record.update(loss.item(), class_labels.size(0))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            torch.cuda.empty_cache()

        print('Epoch: {} Avg Loss: {:.3f} | Constrastive: {:.3f} '.format(epoch, loss_record.avg, loss_cons_record.avg))

        Total_loss.append(loss_record.avg)
        Contrastive_loss.append(loss_cons_record.avg)

        with torch.no_grad():
            if (epoch + 1) % train_report_interval == 0:
                print('Testing on unlabelled examples in the training data...')
                all_acc, old_acc, new_acc, all_acc_v2, old_acc_v2, new_acc_v2 = test_kmeans(wrapper, unlabelled_train_loader, epoch=epoch, save_name='Train ACC Unlabelled', args=args)
            else:
                all_acc, old_acc, new_acc = metrics["all_acc"], metrics["old_acc"], metrics["new_acc"]
            print('Testing on disjoint test set...')
            all_acc_test, old_acc_test, new_acc_test, all_acc_test_v2, old_acc_test_v2, new_acc_test_v2 = test_kmeans(wrapper, test_loader, epoch=epoch, save_name='Test ACC', args=args)
            print(f'Epoch {epoch}, ACC on Old Classes on disjoint test set: {old_acc_test:.4f}...')
            accuracy_old.append(old_acc)
            accuracy_new.append(new_acc)
            accuracy_all.append(all_acc)
        torch.cuda.empty_cache()

        # ----------------
        # LOG
        # ----------------
        args.writer.add_scalar('Loss', loss_record.avg, epoch)
        args.writer.add_scalar('Train Acc Labelled Data', train_acc_record.avg, epoch)
        args.writer.add_scalar('LR', get_mean_lr(optimizer), epoch)

        if (epoch + 1) % train_report_interval == 0:
            print('Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc, new_acc))
            print('Test Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc_test, old_acc_test, new_acc_test))

        # Step schedule
        exp_lr_scheduler.step()

        save_checkpoint(wrapper, args.model_path)
        # The best checkpoint is selected by the accuracy on the Old classes of the disjoint test set
        if old_acc_test > best_test_acc_lab:
            print(f'Best ACC on new Classes on disjoint test set: {new_acc_test:.4f}...')
            best_stats = [all_acc, old_acc, new_acc]
            save_checkpoint(wrapper, args.model_path, suffix='_best')
            best_test_acc_lab = old_acc_test
            best_epoch = epoch
        if all_acc_test > best_all_acc_test:
            best_all_acc_test = all_acc_test
            best_all_acc_test_epoch = epoch
        if new_acc_test_v2 > best_new_acc_test_v2:
            best_new_acc_test_v2 = new_acc_test_v2
            best_new_acc_test_v2_epoch = epoch
        if all_acc_test_v2 > best_all_acc_test_v2:
            best_all_acc_test_v2 = all_acc_test_v2
            best_all_acc_test_v2_epoch = epoch
        print('Best Train Epochs:  {}, Best all_acc_test Epochs: {}, Best all_acc_test_v2 Epochs: {}, Best new_acc_test_v2 Epochs: {}'
              .format(best_epoch, best_all_acc_test_epoch, best_all_acc_test_v2_epoch, best_new_acc_test_v2_epoch))

    print('############# Final Reports #############')
    if best_stats:
        print('Best Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(best_stats[0], best_stats[1], best_stats[2]))
    print('Best Train Epochs:  {}, Best all_acc_test Epochs: {}, Best all_acc_test_v2 Epochs: {}, Best new_acc_test_v2 Epochs: {}'
          .format(best_epoch, best_all_acc_test_epoch, best_all_acc_test_v2_epoch, best_new_acc_test_v2_epoch))
    plot_a_loss(np.arange(0, int(args.epochs)), np.array(Total_loss), "Total", args.log_dir)
    plot_a_loss(np.arange(0, int(args.epochs)), np.array(Contrastive_loss), "Contrastive", args.log_dir)
    plot_acc(np.arange(0, int(args.epochs)), accuracy_old, accuracy_new, accuracy_all, "features", args.log_dir)


def train_stage2(wrapper, train_loader, args):
    """
    Stage 2: distill the distance-selected attention map of the frozen Stage-1 ViT into the router.

    For each image the teacher map A^{h*} comes from the head whose top-K patches, once removed, degrade the
    feature the most (ATSPatcher.get_router_teacher). The router is trained with
        L = w_map * tau^2 * KL(softmax(log A^{h*} / tau) || softmax(R(z) / tau))
          + w_rank * (1 - corr(R(z), rank(A^{h*})))
          + w_topk * CE(R(z), TopK(A^{h*})).
    Only the router is trained; the ViT, projection head and patch projection stay frozen.
    """
    config = wrapper.config
    router_lr = float(config.get('region_router_lr', 1e-4))
    temperature = float(config.get('stage2_distill_temperature', 0.5))
    map_weight = float(config.get('stage2_map_weight', 1.0))
    rank_weight = float(config.get('stage2_rank_weight', 1.0))
    topk_weight = float(config.get('stage2_topk_weight', 1.0))
    head_distance = str(config.get('stage2_head_distance', 'euclidean'))
    patcher = wrapper.patch_embed
    if patcher.region_router is None:
        raise ValueError('Stage 2 requires patch_embed_config.enable_region_router=true')

    print(
        '[STAGE 2]: distance-selected attention-map distillation | '
        f'{head_distance} head labels | frozen Stage-1 backbone and projection head | '
        f'{args.epochs} router-only epochs'
    )

    teacher_backbone = deepcopy(wrapper.model).eval()
    for parameter in teacher_backbone.parameters():
        parameter.requires_grad = False
    for parameter in wrapper.parameters():
        parameter.requires_grad = False
    for parameter in patcher.region_router.parameters():
        parameter.requires_grad = True

    router_params = [parameter for parameter in patcher.region_router.parameters() if parameter.requires_grad]
    router_optimizer = AdamW(router_params, lr=router_lr, weight_decay=args.weight_decay)
    router_scheduler = lr_scheduler.CosineAnnealingLR(router_optimizer, T_max=args.epochs, eta_min=router_lr * 1e-2)

    def router_distillation(router_scores, teacher_maps):
        if router_scores.shape != teacher_maps.shape:
            raise RuntimeError(
                'Router/teacher shape mismatch: '
                f'{tuple(router_scores.shape)} vs {tuple(teacher_maps.shape)}'
            )

        # Map loss: KL between temperature-scaled teacher and router distributions
        teacher_logits = torch.log(teacher_maps.clamp_min(1e-8))
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        map_loss = F.kl_div(
            F.log_softmax(router_scores / temperature, dim=-1),
            teacher_probs,
            reduction='batchmean',
        ) * temperature ** 2

        # Rank loss: 1 - Pearson correlation between router scores and teacher ranks
        teacher_ranks = teacher_maps.argsort(dim=-1).argsort(dim=-1).float()
        router_centered = F.normalize(router_scores - router_scores.mean(dim=-1, keepdim=True), dim=-1)
        teacher_ranks = F.normalize(teacher_ranks - teacher_ranks.mean(dim=-1, keepdim=True), dim=-1)
        rank_loss = 1.0 - (router_centered * teacher_ranks).sum(dim=-1).mean()

        # Top-K loss: cross-entropy towards the uniform distribution over the teacher's top-K patches
        topk = patcher.topk_count(router_scores.shape[-1])
        teacher_topk = teacher_maps.topk(topk, dim=-1).indices
        teacher_mask = torch.zeros_like(router_scores)
        teacher_mask.scatter_(-1, teacher_topk, 1.0)
        topk_targets = teacher_mask / float(topk)
        topk_loss = -(topk_targets * F.log_softmax(router_scores, dim=-1)).sum(dim=-1).mean()

        # Diagnostics: top-K recall of the router and normalized entropy of its distribution
        router_topk = router_scores.topk(topk, dim=-1).indices
        router_mask = torch.zeros_like(router_scores)
        router_mask.scatter_(-1, router_topk, 1.0)
        topk_recall = ((router_mask * teacher_mask).sum(dim=-1) / float(topk)).mean()
        entropy = (
            -(F.softmax(router_scores, dim=-1) * F.log_softmax(router_scores, dim=-1)).sum(dim=-1)
            / math.log(router_scores.shape[-1])
        ).mean()

        loss = map_weight * map_loss + rank_weight * rank_loss + topk_weight * topk_loss
        diagnostics = {
            'map': map_loss.detach(),
            'rank': rank_loss.detach(),
            'topk': topk_loss.detach(),
            'recall': topk_recall.detach(),
            'entropy': entropy.detach(),
        }
        return loss, diagnostics

    best_recall = -1.0
    best_patch_embed_state = None
    for epoch in range(args.epochs):
        wrapper.model.eval()
        wrapper.projection_head.eval()
        patcher.region_router.train()
        records = {key: AverageMeter() for key in ('loss', 'map', 'rank', 'topk', 'recall', 'entropy', 'grad')}
        selected_head_count = None
        sample_count = 0

        for batch in tqdm(train_loader):
            images = torch.cat(batch[0], dim=0).to(device)
            teacher_maps, selected_head_idx, head_distances = patcher.get_router_teacher(
                images, teacher_backbone, distance=head_distance)
            router_scores = patcher.get_router_scores(images)
            loss, diagnostics = router_distillation(router_scores, teacher_maps)

            router_optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(router_params, max_norm=1.0)
            router_optimizer.step()

            batch_size = images.shape[0]
            sample_count += batch_size
            n_heads = head_distances.shape[1]
            if selected_head_count is None:
                selected_head_count = torch.zeros(n_heads, dtype=torch.long, device=device)
            selected_head_count += torch.bincount(selected_head_idx, minlength=n_heads)
            records['loss'].update(loss.item(), batch_size)
            records['grad'].update(float(grad_norm), batch_size)
            for key, value in diagnostics.items():
                records[key].update(value.item(), batch_size)

        router_scheduler.step()
        selected_head_frequency = selected_head_count.float() / max(sample_count, 1)
        print(
            f'Distill Epoch {epoch} Loss {records["loss"].avg:.4f} | '
            f'Map KL {records["map"].avg:.4f} | '
            f'Rank {records["rank"].avg:.4f} | '
            f'Top-K CE {records["topk"].avg:.4f} | '
            f'Top-K Recall {records["recall"].avg:.4f} | '
            f'Entropy {records["entropy"].avg:.4f} | '
            f'Grad {records["grad"].avg:.4f} | '
            'Distance-selected Head Frequency '
            f'{[round(value, 4) for value in selected_head_frequency.tolist()]}'
        )
        args.writer.add_scalar('Router Loss', records['loss'].avg, epoch)
        args.writer.add_scalar('Router Top-K Recall', records['recall'].avg, epoch)

        if records['recall'].avg > best_recall:
            best_recall = records['recall'].avg
            best_patch_embed_state = {
                key: value.detach().cpu().clone()
                for key, value in patcher.state_dict().items()
            }

    # Last checkpoint, and the best one (router with the highest top-K recall)
    save_checkpoint(wrapper, args.model_path)
    save_checkpoint(wrapper, args.model_path, suffix='_best')
    if best_patch_embed_state is not None:
        torch.save(best_patch_embed_state, args.model_path[:-3] + '_patch_embed_best.pt')
    print(f'Stage 2 router training complete | best selected-map Top-K recall {best_recall:.4f}')


def plot_a_loss(x, y, name, save_dir):

    SMALL_SIZE = 14
    MEDIUM_SIZE = 18
    BIGGER_SIZE = 20
    plt.rc('font', size=SMALL_SIZE)
    plt.rc('axes', titlesize=MEDIUM_SIZE)
    plt.rc('axes', labelsize=MEDIUM_SIZE)
    plt.rc('xtick', labelsize=SMALL_SIZE)
    plt.rc('ytick', labelsize=SMALL_SIZE)
    plt.rc('legend', fontsize=SMALL_SIZE)
    plt.rc('figure', titlesize=BIGGER_SIZE)

    plt.figure(figsize=(10, 10))
    plt.title(name + " Loss")
    plt.grid(color='gray', linestyle='--', linewidth=0.5)
    plt.plot(x, y, 'cornflowerblue', linewidth=3)
    plt.xlim(0, max(x.shape[0] - 1, 1))
    plt.locator_params(axis='y', nbins=10)
    plt.xlabel("epochs")
    plt.ylabel(" Loss")
    plt.savefig(os.path.join(save_dir, name + "_Loss.png"))
    plt.close()


def plot_acc(x, old, new, all, name, save_dir):
    SMALL_SIZE = 14
    MEDIUM_SIZE = 18
    BIGGER_SIZE = 20
    plt.rc('font', size=SMALL_SIZE)
    plt.rc('axes', titlesize=MEDIUM_SIZE)
    plt.rc('axes', labelsize=MEDIUM_SIZE)
    plt.rc('xtick', labelsize=SMALL_SIZE)
    plt.rc('ytick', labelsize=SMALL_SIZE)
    plt.rc('legend', fontsize=MEDIUM_SIZE)
    plt.rc('figure', titlesize=BIGGER_SIZE)

    plt.figure(figsize=(10, 10))
    plt.title("Accuracy using " + name + " for clustering")
    plt.grid(color='gray', linestyle='--', linewidth=0.5)

    plt.plot(x, old, color='cornflowerblue', label='Old', linewidth=3)
    plt.plot(x, new, color='orangered', label='New', linewidth=3)
    plt.plot(x, all, color='limegreen', label='All', linewidth=3)
    plt.xlabel("epochs")
    plt.ylabel("Accuray")
    plt.xlim(0, max(x.shape[0] - 1, 1))
    plt.locator_params(axis='both', nbins=10)
    plt.legend()
    plt.savefig(os.path.join(save_dir, "Accuracy_" + name + ".png"))
    plt.close()


def extract_labeled_protos(model, train_loader, args):
    """
    SS-k-means on the training set, followed by k-means on the prototypes of the known classes to build a
    hierarchy of coarser cluster assignments (SelEx).

    Returns:
        ids: uq_idx of every training instance (in loader order)
        all_preds: finest cluster assignment
        prototype_higher: list of cluster centers, finest first
        preds_higher: list of cluster assignments, finest first
        metrics: SS-k-means accuracies on the unlabelled training instances
    """
    model.eval()

    all_feats = []
    targets = np.array([])
    mask = np.array([])
    ids = np.array([])
    mask_cls = np.array([])
    metrics = dict()

    for batch_idx, (images, label, uq_idx, mask_lab_) in enumerate(tqdm(train_loader)):
        images = images[0].to(device)
        label, mask_lab_ = label.to(device), mask_lab_.to(device).bool()

        feats = model(images)
        all_feats.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
        targets = np.append(targets, label.cpu().numpy())
        ids = np.append(ids, uq_idx.cpu().numpy())
        mask = np.append(mask, mask_lab_.cpu().bool().numpy())
        mask_cls = np.append(mask_cls, np.array([True if x.item() in range(len(args.train_classes))
                                                 else False for x in label]))
    mask = mask.astype(bool)
    mask_cls = mask_cls.astype(bool)
    # -----------------------
    # K-MEANS
    # -----------------------
    all_feats = np.concatenate(all_feats)
    l_feats = all_feats[mask]  # Get labelled set
    u_feats = all_feats[~mask]  # Get unlabelled set
    l_targets = targets[mask]  # Get labelled targets
    u_targets = targets[~mask]  # Get unlabelled targets
    n_samples = len(targets)

    if args.unbalanced:
        cluster_size = None
    else:
        cluster_size = math.ceil(n_samples / (args.num_labeled_classes + args.num_unlabeled_classes))
    kmeanssem = SemiSupKMeans(k=args.num_labeled_classes + args.num_unlabeled_classes, tolerance=1e-4,
                              max_iterations=10, init='k-means++',
                              n_init=1, random_state=None, n_jobs=None, pairwise_batch_size=1024,
                              mode=None, protos=None, cluster_size=cluster_size)

    l_feats, u_feats, l_targets, u_targets = (torch.from_numpy(x).to(device) for
                                              x in (l_feats, u_feats, l_targets, u_targets))

    kmeanssem.fit_mix(u_feats, l_feats, l_targets)
    all_preds = kmeanssem.labels_
    mask_cls = mask_cls[~mask]
    preds = all_preds.cpu().numpy()[~mask]
    all_acc, old_acc, new_acc, all_acc_v2, old_acc_v2, new_acc_v2 = log_accs_from_preds(
        y_true=u_targets.cpu().numpy(), y_pred=preds, mask=mask_cls, eval_funcs=args.eval_funcs,
        save_name='SS-K-Means Train ACC Unlabelled', print_output=True)
    metrics["all_acc"], metrics["old_acc"], metrics["new_acc"] = all_acc, old_acc, new_acc
    metrics["all_acc_v2"], metrics["old_acc_v2"], metrics["new_acc_v2"] = all_acc_v2, old_acc_v2, new_acc_v2

    prototype_higher = []
    prototypes = kmeanssem.cluster_centers_
    prototype_higher.append(prototypes.clone())
    n_labeled = args.num_labeled_classes
    n_novel = args.num_unlabeled_classes
    label_proto = prototypes.cpu().numpy()[:args.num_labeled_classes, :]
    preds_higher = []

    preds_higher.append(all_preds.clone())
    print('Hierarchy clustering')
    mask_known = (all_preds < args.num_labeled_classes).cpu().numpy()
    l_feats = all_feats[mask_known]
    u_feats = all_feats[~mask_known]
    l_feats, u_feats = (torch.from_numpy(x).to(device) for x in (l_feats, u_feats))

    # Halve the number of clusters at every level until a single known cluster is left
    while n_labeled > 1:
        n_labeled = max(int(n_labeled / 2), 1)
        n_novel = max(int(n_novel / 2), 1)

        kmeans_l = KMeans(n_clusters=n_labeled, random_state=0).fit(label_proto)
        preds_labels = torch.from_numpy(kmeans_l.labels_).to(device)
        level_l_targets = preds_labels[all_preds[mask_known]]
        if args.unbalanced:
            cluster_size = None
        else:
            cluster_size = math.ceil(n_samples / (n_labeled + n_novel))
        kmeans_higher = SemiSupKMeans(k=n_labeled + n_novel, tolerance=1e-4,
                                      max_iterations=10, init='k-means++',
                                      n_init=1, random_state=None, n_jobs=None, pairwise_batch_size=1024,
                                      mode=None, protos=None, cluster_size=cluster_size)
        kmeans_higher.fit_mix(u_feats, l_feats, level_l_targets)
        preds_level = kmeans_higher.labels_
        prototypes_level = kmeans_higher.cluster_centers_
        prototype_higher.append(prototypes_level.clone())
        preds_higher.append(preds_level.to(device).clone())

    return ids, all_preds, prototype_higher, preds_higher, metrics


def test_kmeans(model, test_loader, epoch, save_name, args):
    """K-means (kmeans_pytorch) on the features of `test_loader`; used to monitor training."""

    model.eval()
    all_feats = []

    targets = np.array([])
    mask = np.array([])

    for batch_idx, (images, label, _) in enumerate(tqdm(test_loader)):

        images = images.to(device)
        feats = model(images)
        all_feats.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
        targets = np.append(targets, label.cpu().numpy())
        mask = np.append(mask, np.array([True if x.item() in range(len(args.train_classes))
                                         else False for x in label]))

    mask = mask.astype(bool)
    all_feats = np.concatenate(all_feats)

    preds, prototypes = kmeans(X=torch.from_numpy(all_feats).to(device),
                               num_clusters=args.num_unlabeled_classes + args.num_labeled_classes,
                               distance='euclidean', device=device, tqdm_flag=False)
    preds = preds.cpu().numpy()

    all_acc_v1, old_acc_v1, new_acc_v1, all_acc_v2, old_acc_v2, new_acc_v2 = log_accs_from_preds(
        y_true=targets, y_pred=preds, mask=mask, T=epoch, eval_funcs=args.eval_funcs, save_name=save_name,
        writer=args.writer, print_output=True)

    return all_acc_v1, old_acc_v1, new_acc_v1, all_acc_v2, old_acc_v2, new_acc_v2


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
            description='SubViT training',
            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--stage', type=int, default=1, choices=[1, 2])
    parser.add_argument('--model_cfg', type=str, required=True, help='configs/{dataset}_stage{1,2}.yaml')
    parser.add_argument('--backbone', type=str, default='dinov2', choices=['dinov2', 'dinov1'])
    parser.add_argument('--dataset_name', type=str, default='cub', help='options: cub, aircraft, scars')
    parser.add_argument('--warmup_model_dir', type=str, default=None,
                        help='Stage 2: path to the Stage-1 checkpoint .../checkpoints/model.pt')
    parser.add_argument('--use_best_model', type=str2bool, default=False,
                        help='Stage 2: start from model_best.pt instead of model.pt of the Stage-1 run')

    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v1', 'v2'])
    parser.add_argument('--prop_train_labels', type=float, default=0.5)

    parser.add_argument('--grad_from_block', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--exp_root', type=str, default=exp_root)
    parser.add_argument('--transform', type=str, default='imagenet')
    parser.add_argument('--seed', default=1, type=int)

    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--sup_con_weight', type=float, default=0.35)
    parser.add_argument('--n_views', default=2, type=int)
    parser.add_argument('--contrast_unlabel_only', type=str2bool, default=False)
    parser.add_argument('--strategy', type=str, default='zero_one')
    parser.add_argument('--cluster_momentum', type=float, default=1)
    parser.add_argument('--unsupervised_smoothing', type=float, default=1)
    parser.add_argument('--distance', type=str, default='euclidean', help='options: euclidean, cosine')

    parser.add_argument('--train_report_interval', default=20, type=int)
    parser.add_argument('--prototype_extraction_interval', default=1, type=int)
    parser.add_argument('--unbalanced', type=str2bool, default=False)
    parser.add_argument('--report', type=str2bool, default=True,
                        help='Evaluate the best and the last checkpoints with SS-k-means after training')

    # ----------------------
    # INIT
    # ----------------------
    args = parser.parse_args()
    if args.stage == 2 and args.warmup_model_dir is None:
        raise ValueError('Stage 2 requires --warmup_model_dir pointing to a Stage-1 checkpoint')

    args = get_class_splits(args)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)

    # Dataset-specific hyper-parameters come from the config file
    print(f'Experiment initialized with config: {args.model_cfg}')
    model_cfg = OmegaConf.load(args.model_cfg)
    args.grad_from_block = model_cfg.get('grad_from_block', args.grad_from_block)
    args.lr = model_cfg.get('lr', args.lr)
    args.unsupervised_smoothing = model_cfg.get('unsupervised_smoothing', args.unsupervised_smoothing)

    init_experiment(args=args, exp_name=f'{args.dataset_name}_{args.backbone}_stage{args.stage}')
    print(f'Using evaluation function {args.eval_funcs[0]} to print results')

    # ----------------------
    # BASE MODEL
    # ----------------------
    args.interpolation = 3
    args.crop_pct = 0.875
    vits = get_vit_module(args.backbone)
    model = load_dino_backbone(args.backbone)

    # Stage 2 starts from the Stage-1 checkpoint
    if args.warmup_model_dir is not None:
        if args.use_best_model:
            args.warmup_model_dir = args.warmup_model_dir[:-3] + '_best.pt'
        model.load_state_dict(torch.load(args.warmup_model_dir, map_location='cpu'))
        print(f'Backbone resumed from {args.warmup_model_dir}')
    model.to(device)

    args.image_size = 224
    args.feat_dim = 768
    args.num_mlp_layers = 3
    args.mlp_out_dim = 65536

    # ----------------------
    # HOW MUCH OF BASE MODEL TO FINETUNE
    # ----------------------
    for m in model.parameters():
        m.requires_grad = False

    for name, m in model.named_parameters():
        if 'block' in name:
            block_num = int(name.split('.')[1])
            if block_num >= args.grad_from_block:
                m.requires_grad = True

    # --------------------
    # CONTRASTIVE TRANSFORM
    # --------------------
    train_transform, test_transform = get_transform(args.transform, image_size=args.image_size, args=args)
    train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=args.n_views)

    # --------------------
    # DATASETS
    # --------------------
    train_dataset, test_dataset, unlabelled_train_examples_test, datasets = get_datasets(args.dataset_name,
                                                                                         train_transform,
                                                                                         test_transform,
                                                                                         args)

    # --------------------
    # SAMPLER
    # Sampler which balances labelled and unlabelled examples in each batch
    # --------------------
    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    sample_weights = [1 if i < label_len else label_len / (unlabelled_len + label_len) for i in range(len(train_dataset))]
    sample_weights = torch.DoubleTensor(sample_weights)
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(train_dataset))

    # --------------------
    # DATALOADERS
    # --------------------
    merge_train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False)

    train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False,
                              sampler=sampler, drop_last=True)
    test_loader_unlabelled = DataLoader(unlabelled_train_examples_test, num_workers=args.num_workers,
                                        batch_size=args.batch_size, shuffle=False)
    test_loader_labelled = DataLoader(test_dataset, num_workers=args.num_workers,
                                      batch_size=args.batch_size, shuffle=False)

    # ----------------------
    # PROJECTION HEAD
    # ----------------------
    projection_head = vits.DINOHead(in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers)
    if args.warmup_model_dir is not None:
        # model.pt -> model_proj_head.pt, model_best.pt -> model_proj_head_best.pt
        ckpt_dir, ckpt_name = os.path.split(args.warmup_model_dir)
        proj_head_path = os.path.join(ckpt_dir, ckpt_name.replace('model', 'model_proj_head', 1))
        projection_head.load_state_dict(torch.load(proj_head_path, map_location='cpu'))
    projection_head.to(device)

    # ----------------------
    # SUBVIT (ViT + ATS patcher)
    # ----------------------
    model = init_subvit_wrapper(model, projection_head, model_cfg=model_cfg, device=device)

    # ----------------------
    # TRAIN
    # ----------------------
    if args.stage == 1:
        train_stage1(model, train_loader, test_loader_labelled, test_loader_unlabelled, merge_train_loader, args)
    else:
        train_stage2(model, train_loader, args)

    if args.report:
        eval_script = os.path.join(REPO_ROOT, 'methods', 'clustering', 'evaluate.py')
        for use_best in (True, False):
            print(f"Reports for the {'best' if use_best else 'last'} checkpoint:", flush=True)
            subprocess.run([
                sys.executable, eval_script,
                '--dataset_name', args.dataset_name,
                '--backbone', args.backbone,
                '--model_cfg', args.model_cfg,
                '--checkpoint', args.model_path,
                '--use_best_model', str(use_best),
                '--batch_size', str(args.batch_size),
                '--num_workers', str(args.num_workers),
            ], check=False)
    print(args.model_path)
