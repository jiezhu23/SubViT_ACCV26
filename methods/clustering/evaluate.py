"""
Evaluate a SubViT checkpoint on the GCD split with semi-supervised k-means (SS-k-means), following GCD/SelEx.

CLS features of all training images are extracted, SS-k-means is fitted with the labelled instances as anchors,
and clustering accuracy is reported on the unlabelled training instances. The paper reports
'SS-K-Means Train ACC Unlabelled_v2' (All / Old / New).
"""
import os
import sys
import math
import argparse
import warnings

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import cub_root, aircraft_root, car_root
from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits
from data.cub import CustomCub2011
from data.fgvc_aircraft import FGVCAircraft
from data.stanford_cars import CarsDataset
from models import load_dino_backbone, init_subvit_wrapper
from methods.clustering.faster_mix_k_means_pytorch import K_Means as SemiSupKMeans
from project_utils.general_utils import str2bool, seed_torch
from project_utils.cluster_and_log_utils import log_accs_from_preds

warnings.filterwarnings("ignore")
device = torch.device('cuda')


def get_whole_train_set(dataset_name, transform):
    """All training images (labelled and unlabelled) with their raw class labels."""
    if dataset_name == 'cub':
        return CustomCub2011(root=cub_root, transform=transform, train=True)
    if dataset_name == 'aircraft':
        return FGVCAircraft(root=aircraft_root, transform=transform, split='trainval')
    if dataset_name == 'scars':
        return CarsDataset(data_dir=car_root, transform=transform, train=True)
    raise NotImplementedError(f'Unsupported dataset: {dataset_name}')


def checkpoint_file(model_path, name):
    """Sibling checkpoint file: e.g. model_best.pt -> model_patch_embed_best.pt for name='model_patch_embed'."""
    ckpt_dir, ckpt_name = os.path.split(model_path)
    return os.path.join(ckpt_dir, ckpt_name.replace('model', name, 1))


@torch.no_grad()
def extract_features(model, loader):
    """L2-normalized CLS features and raw labels, keyed by the unique index (uq_idx) of every image."""
    model.eval()
    feats, labels = {}, {}
    for images, label, uq_idx in tqdm(loader):
        features = model(images.to(device))
        features = torch.nn.functional.normalize(features, dim=-1).cpu()
        for f, t, uq in zip(features, label, uq_idx):
            feats[int(uq)] = f
            labels[int(uq)] = int(t)
    return feats, labels


def test_kmeans_semi_sup(feats, labels, train_dataset, args):
    """
    SS-k-means on the merged training set (labelled instances first, as in the GCD data loader); clustering
    accuracy on the unlabelled instances.
    """
    target_transform_dict = {cls: i for i, cls in enumerate(list(args.train_classes) + list(args.unlabeled_classes))}
    l_uq_idxs = train_dataset.labelled_dataset.uq_idxs
    u_uq_idxs = train_dataset.unlabelled_dataset.uq_idxs
    order = [int(uq) for uq in l_uq_idxs] + [int(uq) for uq in u_uq_idxs]

    all_feats = torch.stack([feats[uq] for uq in order]).to(device)
    all_feats = torch.nn.functional.normalize(all_feats, dim=-1).cpu().numpy()
    targets = np.array([target_transform_dict[labels[uq]] for uq in order], dtype=np.float64)
    mask_lab = np.array([True] * len(l_uq_idxs) + [False] * len(u_uq_idxs))   # labelled instances
    mask_cls = targets < len(args.train_classes)                                 # instances of Old classes

    l_feats = all_feats[mask_lab]
    u_feats = all_feats[~mask_lab]
    l_targets = targets[mask_lab]
    u_targets = targets[~mask_lab]

    K = args.num_labeled_classes + args.num_unlabeled_classes
    cluster_size = None if args.unbalanced else math.ceil(len(targets) / K)
    kmeans = SemiSupKMeans(k=K, tolerance=1e-4, max_iterations=args.max_kmeans_iter, init='k-means++',
                           n_init=args.k_means_init, random_state=None, n_jobs=None, pairwise_batch_size=1024,
                           mode=None, protos=None, cluster_size=cluster_size)

    l_feats, u_feats, l_targets, u_targets = (torch.from_numpy(x).to(device) for
                                              x in (l_feats, u_feats, l_targets, u_targets))

    kmeans.fit_mix(u_feats, l_feats, l_targets)
    all_preds = kmeans.labels_.cpu().numpy()

    preds = all_preds[~mask_lab]
    mask = mask_cls[~mask_lab]
    return log_accs_from_preds(y_true=u_targets.cpu().numpy(), y_pred=preds, mask=mask, eval_funcs=args.eval_funcs,
                               save_name='SS-K-Means Train ACC Unlabelled', print_output=True)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
            description='SubViT SS-k-means evaluation',
            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--checkpoint', type=str, required=True, help='path to .../checkpoints/model.pt')
    parser.add_argument('--use_best_model', type=str2bool, default=True,
                        help='evaluate model_best.pt instead of model.pt')
    parser.add_argument('--model_cfg', type=str, required=True, help='config used to train the checkpoint')
    parser.add_argument('--backbone', type=str, default='dinov2', choices=['dinov2', 'dinov1'])
    parser.add_argument('--dataset_name', type=str, default='cub', help='options: cub, aircraft, scars')
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--max_kmeans_iter', type=int, default=10)
    parser.add_argument('--k_means_init', type=int, default=10)
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v1', 'v2'])
    parser.add_argument('--unbalanced', type=str2bool, default=False)

    args = parser.parse_args()
    seed_torch(1)
    args = get_class_splits(args)
    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.interpolation = 3
    args.crop_pct = 0.875
    _, test_transform = get_transform('imagenet', image_size=224, args=args)

    # ----------------------
    # MODEL
    # ----------------------
    model_path = args.checkpoint[:-3] + '_best.pt' if args.use_best_model else args.checkpoint
    model = load_dino_backbone(args.backbone)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.to(device)
    print(f'Using weights from {model_path}')

    model = init_subvit_wrapper(model, None, model_cfg=args.model_cfg, device=device)

    # Patcher weights (the Stage-2 router); the patch projection itself is copied from the backbone
    patch_embed_path = checkpoint_file(model_path, 'model_patch_embed')
    if patch_embed_path != model_path and os.path.exists(patch_embed_path):
        missing, unexpected = model.patch_embed.load_state_dict(
            torch.load(patch_embed_path, map_location='cpu'), strict=False)
        if missing:
            raise RuntimeError(f'Missing patcher weights in {patch_embed_path}: {missing}')
        if unexpected:
            print(f'Ignoring unused patcher weights: {unexpected}')
        print(f'Loaded patcher weights from {patch_embed_path}')
    elif model.patch_embed.region_router is not None:
        raise FileNotFoundError(f'Router weights not found: {patch_embed_path}')

    # ----------------------
    # FEATURES OF ALL TRAINING IMAGES
    # ----------------------
    whole_train_set = get_whole_train_set(args.dataset_name, test_transform)
    loader = DataLoader(whole_train_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    feats, labels = extract_features(model, loader)

    # ----------------------
    # SS-K-MEANS
    # ----------------------
    seed_torch(0)
    train_dataset, _, _, _ = get_datasets(args.dataset_name, None, None, args)
    print('Performing SS-K-Means on all in the training data...')
    test_kmeans_semi_sup(feats, labels, train_dataset, args)
