"""Debug visualization of the patches selected for subdivision (enabled by `backbone.debug_vis` in the config)."""
import os

import torch
from torchvision.utils import save_image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@torch.no_grad()
def save_selection_vis(images, retina_mask, patch_size, out_dir='rp_vis', fade=0.3):
    """
    Save a grid where the subdivided patches keep their colors (with a red border) and the other patches are faded.

    Args:
        images (torch.Tensor): (B, 3, H, W) ImageNet-normalized images
        retina_mask (torch.Tensor): (B, H // patch_size, W // patch_size) binary map of the selected patches
        patch_size (int): ViT patch size
        out_dir (str): output folder, files are named vis_patch_{i}.png
    """
    os.makedirs(out_dir, exist_ok=True)
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    vis = (images * std + mean).clamp(0, 1)

    mask = retina_mask.float().repeat_interleave(patch_size, dim=1).repeat_interleave(patch_size, dim=2).unsqueeze(1)
    vis = vis * (mask + (1 - mask) * fade)

    # Red borders around the selected patches
    border = torch.zeros_like(mask, dtype=torch.bool)
    border[..., 0::patch_size, :] = True
    border[..., patch_size - 1::patch_size, :] = True
    border[..., :, 0::patch_size] = True
    border[..., :, patch_size - 1::patch_size] = True
    border = border & mask.bool()
    red = torch.tensor([1.0, 0.0, 0.0], device=images.device).view(1, 3, 1, 1).expand_as(vis)
    vis = torch.where(border.expand_as(vis), red, vis)

    idx = len([f for f in os.listdir(out_dir) if f.startswith('vis_patch_')])
    save_path = os.path.join(out_dir, f'vis_patch_{idx}.png')
    save_image(vis.cpu(), save_path, nrow=8)
    return save_path
