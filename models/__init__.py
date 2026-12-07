"""SubViT: a DINO ViT whose input sequence is built by Attention-based Token Subdivision (ATS)."""
import torch
import torch.nn as nn
from omegaconf import OmegaConf, DictConfig

from config import dinov1_pretrain_path, dinov2_pretrain_path
from .patching import make_patch_embed
from .patching.visualization import save_selection_vis


def get_vit_module(backbone):
    """Module that defines `vit_base` and `DINOHead` for the given backbone ('dinov2' or 'dinov1')."""
    if backbone == 'dinov2':
        from models import retina_transformer2 as vits
    elif backbone == 'dinov1':
        from models import retina_transformer as vits
    else:
        raise ValueError(f'Unsupported backbone: {backbone}')
    return vits


def load_dino_backbone(backbone):
    """ViT-B with pretrained DINO weights: DINOv2 ViT-B/14 (4 registers) or DINOv1 ViT-B/16."""
    vits = get_vit_module(backbone)
    model = vits.vit_base()
    pretrain_path = dinov2_pretrain_path if backbone == 'dinov2' else dinov1_pretrain_path
    model.load_state_dict(torch.load(pretrain_path, map_location='cpu'))
    print(f'Loaded {backbone} weights from {pretrain_path}')
    return model


class SubViTWrapper(nn.Module):
    """
    ViT backbone + projection head + ATS patcher.

    forward(images) builds the subtoken sequence with the patcher and returns the CLS feature of the ViT.

    Args:
        model (nn.Module): ViT backbone (models/retina_transformer*.py)
        projection_head (nn.Module or None): DINOHead used by the training losses
        config (DictConfig): model config (see configs/*.yaml)
        device (str): device to run on
    """
    def __init__(self, model, projection_head, config, device='cuda'):
        super().__init__()
        self.model = model
        self.model.use_retina_patch = True
        self.projection_head = projection_head
        self.config = config
        self.model.to(device)
        if self.projection_head is not None:
            self.projection_head.to(device)

        self._init_patch_embed()
        self.patch_embed.to(device)

    def _init_patch_embed(self):
        self.patch_embed = make_patch_embed(self.config.patch_embed_config)
        # The patcher shares the (frozen) patch projection of the pretrained backbone
        self.patch_embed.convert_conv_to_linear(self.model.patch_embed.proj, test=True)
        self.patch_embed.eval()
        for param in self.patch_embed.patch_embed.parameters():
            param.requires_grad = False

    def forward(self, images, selection_method=None):
        """
        Args:
            images (torch.Tensor): (B, C, H, W) normalized images
            selection_method (str): overrides `patch_embed_config.selection_method` ('random' or 'region_router')

        Returns:
            torch.Tensor: (B, D) CLS features
        """
        data = self.patch_embed(images, self.model, selection_method=selection_method)
        if self.config.backbone.get('debug_vis', False):
            save_path = save_selection_vis(images, data['retina_mask'], self.patch_embed.dynamic_patch_base_size)
            print(f'Selection visualization saved to {save_path}')
        return self.model(data)

    def train(self, mode=True):
        self.training = mode
        self.model.train(mode)
        if self.projection_head is not None:
            self.projection_head.train(mode)
        self.patch_embed.train(mode)
        return self

    def eval(self):
        return self.train(False)

    @property
    def device(self):
        return next(self.model.parameters()).device


def init_subvit_wrapper(model, projection_head, model_cfg, device='cuda'):
    """Build a SubViTWrapper from a ViT backbone and a yaml config path (or a loaded DictConfig)."""
    config = model_cfg if isinstance(model_cfg, DictConfig) else OmegaConf.load(model_cfg)
    config.backbone.dynamic_patch_base_size = model.patch_size

    print(f'SubViT initialized with config:\n{OmegaConf.to_yaml(config, resolve=True)}')
    return SubViTWrapper(model, projection_head, config=config, device=device)
