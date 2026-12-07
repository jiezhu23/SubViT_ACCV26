"""
Attention-based Token Subdivision (ATS).

The patcher turns an image into the SubViT input sequence [T', I]:
    I  : the N base patches of the image, embedded by the (frozen) ViT patch projection W_p;
    T' : K*f^2 subtokens, obtained by bilinearly upscaling each of the top-K selected patches by f and
         splitting it into an f x f grid of patches. Subtokens get bicubic-interpolated positional embeddings.

The top-K patches (K = `retina_ratio` * N) are selected by
    - 'random'        (Stage 1): the last-block CLS-to-patch attention of one uniformly sampled head,
                                 computed on the base tokens by an extra no-grad backbone pass;
    - 'region_router' (Stage 2 / inference): the score map of the lightweight attention network R
                                 (models/patching/attention_predictor.py), predicted from the base patch embeddings.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .attention_predictor import AttentionPredictor


class ATSPatcher(nn.Module):

    def __init__(self, dynamic_patch_base_size, emb_dim, patch_config):
        """
        Args:
            dynamic_patch_base_size (int): ViT patch size P (16 for DINOv1, 14 for DINOv2)
            emb_dim (int): ViT embedding dim D
            patch_config (DictConfig): `patch_embed_config` of the yaml config
        """
        super().__init__()

        in_feature = dynamic_patch_base_size ** 2 * 3
        # Shared patch projection W_p; its weights are copied from the backbone (see convert_conv_to_linear)
        self.patch_embed = nn.Linear(in_features=in_feature, out_features=emb_dim, bias=True)
        self.patch_embed.bias.data = torch.zeros_like(self.patch_embed.bias.data)

        self.dynamic_patch_base_size = dynamic_patch_base_size
        self.emb_dim = emb_dim
        self.patch_config = patch_config
        self.retina_ratio = patch_config.retina_ratio
        self.scale_factor = patch_config.scale_factor
        self.interpolate_offset = 0.1

        self.region_router = None
        if patch_config.get('enable_region_router', False):
            self.region_router = AttentionPredictor(
                input_dim=emb_dim,
                hidden_dim=int(patch_config.get('region_router_dim', 192)),
                depth=int(patch_config.get('region_router_depth', 3)),
                output_heads=1,
            )

    @torch.no_grad()
    def convert_conv_to_linear(self, conv_layer, test=False):
        """
        Copy the weight and bias of the backbone's Conv2d patch embedding into the Linear layer `self.patch_embed`.
        """
        conv_weight = conv_layer.weight.data
        assert conv_weight.view(conv_weight.size(0), -1).shape == self.patch_embed.weight.data.shape, \
            f"Conv2d weight shape: {conv_weight.shape}, Linear weight shape: {self.patch_embed.weight.data.shape}"

        self.patch_embed.weight.data = conv_weight.view(conv_weight.size(0), -1)
        self.patch_embed.bias.data = conv_layer.bias.data

        if test:
            x = torch.randn(1, 3, 224, 224).to(self.patch_embed.weight.device)
            conv_output = conv_layer(x).flatten(2).transpose(1, 2)
            unfold = nn.Unfold(kernel_size=self.dynamic_patch_base_size, stride=self.dynamic_patch_base_size)
            patches = unfold(x).transpose(1, 2).contiguous()  # (B, N, C*P*P)
            linear_output = self.patch_embed(patches)
            if not torch.allclose(conv_output, linear_output, atol=1e-5):
                raise ValueError("Outputs do not match.")

    def topk_count(self, n_patches):
        """Number of patches K selected for subdivision."""
        return min(n_patches, max(1, int(n_patches * self.retina_ratio)))

    def prepare_base_tokens(self, images, backbone):
        """
        Split images into base patches and embed them.

        Returns:
            dict with
                'patches_img': (B, N, C, P, P) raw pixel patches
                'base_x': (B, N, D) base patch embeddings
                'base_pos': (B, N, D) positional embeddings of the base patches
                'pos_cls_embed': (B, 1, D) positional embedding of the CLS token
                'n_side', 'n_patches', 'height', 'width'
        """
        B, _, H, W = images.shape
        n_side = H // self.dynamic_patch_base_size
        n_patches = n_side * (W // self.dynamic_patch_base_size)
        pos_cls_embed, pos_embed = self.interpolate_pos_encoding(backbone.pos_embed, n_patches, H, W)
        patches_img = self.patchify(images)
        return {
            'patches_img': patches_img,
            'base_x': self.patch_embed(patches_img.flatten(2)),
            'base_pos': pos_embed.repeat(B, 1, 1),
            'pos_cls_embed': pos_cls_embed.repeat(B, 1, 1),
            'n_side': n_side,
            'n_patches': n_patches,
            'height': H,
            'width': W,
        }

    def random_head_scores(self, base, backbone):
        """Stage 1: CLS-to-patch attention of the last block from one uniformly sampled head per image."""
        data = {
            'x': base['base_x'],
            'pos_embed_masked': base['base_pos'],
            'pos_cls_embed': base['pos_cls_embed'],
        }
        with torch.no_grad():
            _, (attn_map, _) = backbone.get_last_self_attention(data)  # (B, n_heads, n_tokens, n_tokens)
        B, n_heads = attn_map.shape[:2]
        head_idx = torch.randint(0, n_heads, (B,)).to(attn_map.device)
        head_maps = attn_map[:, :, 0, -base['n_patches']:]  # CLS row, patch columns
        return head_maps[torch.arange(B, device=attn_map.device), head_idx, :]

    def router_scores(self, base_x):
        """Stage 2 / inference: score map predicted by the router from the base patch embeddings."""
        if self.region_router is None:
            raise RuntimeError("selection_method='region_router' requires enable_region_router=true")
        return self.region_router(base_x)

    def forward(self, images, backbone, selection_method=None):
        """
        Build the SubViT token sequence.

        Args:
            images (torch.Tensor): (B, C, H, W)
            backbone (nn.Module): ViT with `use_retina_patch=True`
            selection_method (str): 'random' or 'region_router'; defaults to patch_config.selection_method

        Returns:
            dict with
                'x': (B, K*f^2 + N, D) token embeddings [subtokens, base tokens]
                     (fewer tokens if training-time token masking is enabled)
                'pos_embed_masked': (B, K*f^2 + N, D) positional embeddings of the tokens
                'pos_cls_embed': (B, 1, D) positional embedding of the CLS token
                'retina_mask': (B, n_side, n_side) binary map of the subdivided patches
        """
        if selection_method is None:
            selection_method = self.patch_config.selection_method

        base = self.prepare_base_tokens(images, backbone)
        B, n_side, n_patches = images.shape[0], base['n_side'], base['n_patches']
        patches_img = base['patches_img']

        if selection_method == 'random':
            scores = self.random_head_scores(base, backbone)
        elif selection_method == 'region_router':
            scores = self.router_scores(base['base_x'])
        else:
            raise NotImplementedError(f"Selection method {selection_method} not implemented")

        # Top-K patches, kept in raster order
        topk_idx = torch.topk(scores, k=self.topk_count(n_patches), dim=1, largest=True)[1]
        topk_idx = topk_idx.sort(dim=1).values
        topk_mask = torch.zeros((B, n_patches), device=images.device)
        topk_mask.scatter_(1, topk_idx, 1.0)

        # Subtokens T': upscale every selected patch by f and split it into f x f patches
        C, P = patches_img.shape[2], patches_img.shape[3]
        selected_patches = torch.gather(patches_img, 1, topk_idx[:, :, None, None, None].expand(-1, -1, C, P, P))
        selected_patches = self.interpolate_square_embed(selected_patches, scale_factor=self.scale_factor)
        selected_patches = selected_patches.view(B, selected_patches.shape[1], -1)
        selected_pos_embed = self.interpolate_patch_pos_encoding_v3(
            original_pos_embed=backbone.pos_embed,
            selected_patch_coords=get_patch_coordinates(topk_idx, n_side),
            imgae_size=(base['height'], base['width']),
            scale_factor=self.scale_factor,
        )

        # Input sequence [T', I]: the parent patches are kept in I
        x = torch.cat([selected_patches, patches_img.flatten(2)], dim=1)
        x_pos_embed = torch.cat([selected_pos_embed, base['base_pos']], dim=1)

        # Training-time token masking: drop `mask_ratio` of all tokens at random,
        # biased by `drop_offset` towards dropping subtokens rather than base tokens
        if self.training and self.patch_config.get('use_mask', False):
            num_mask_patches = int(x.shape[1] * self.patch_config.mask_ratio)
            if num_mask_patches > 0:
                offset = float(self.patch_config.drop_offset)
                rand_scores = torch.cat([
                    torch.rand((B, selected_patches.shape[1]), device=x.device) + offset,
                    torch.rand((B, n_patches), device=x.device) - offset,
                ], dim=1)
                _, drop_indices = torch.topk(rand_scores, k=num_mask_patches, dim=1, largest=True)
                keep_mask = torch.ones((B, x.shape[1]), dtype=torch.bool, device=x.device)
                keep_mask.scatter_(1, drop_indices, False)
                x = x[keep_mask].reshape(B, -1, x.shape[-1])
                x_pos_embed = x_pos_embed[keep_mask].reshape(B, -1, x_pos_embed.shape[-1])

        return {
            'x': self.patch_embed(x),
            'pos_embed_masked': x_pos_embed,
            'pos_cls_embed': base['pos_cls_embed'],
            'retina_mask': topk_mask.reshape(B, n_side, n_side),
        }

    @torch.no_grad()
    def get_router_teacher(self, images, teacher_backbone, distance='euclidean'):
        """
        Stage-2 supervision for the router (distance-selected attention map).

        For each head h of the frozen Stage-1 ViT, the top-K patches of its CLS-to-patch attention are removed
        and the remaining base tokens are forwarded to get the degraded feature x_drop^h. The head
        h* = argmax_h d(x_ori, x_drop^h) provides the target map A^{h*}.

        Returns:
            selected_teacher_maps (B, N): attention map A^{h*} normalized to sum to 1
            selected_head_idx (B,): h*
            head_distances (B, n_heads): d(x_ori, x_drop^h)
        """
        base = self.prepare_base_tokens(images, teacher_backbone)
        n_patches = base['n_patches']
        data = {
            'x': base['base_x'],
            'pos_embed_masked': base['base_pos'],
            'pos_cls_embed': base['pos_cls_embed'],
        }
        original_features, (attn_map, attn_logits) = teacher_backbone.get_last_self_attention(data)
        teacher_maps = attn_map[:, :, 0, -n_patches:]
        teacher_maps = teacher_maps / teacher_maps.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        B, D = base['base_x'].shape[0], base['base_x'].shape[-1]
        k = self.topk_count(n_patches)
        degraded_features = []
        for head_idx in range(teacher_maps.shape[1]):
            head_topk = torch.topk(attn_logits[:, head_idx, 0, -n_patches:], k=k, dim=1).indices
            keep_mask = torch.ones((B, n_patches), dtype=torch.bool, device=images.device)
            keep_mask.scatter_(1, head_topk, False)
            degraded_data = {
                'x': base['base_x'][keep_mask].reshape(B, n_patches - k, D),
                'pos_embed_masked': base['base_pos'][keep_mask].reshape(B, n_patches - k, D),
                'pos_cls_embed': base['pos_cls_embed'],
            }
            degraded_features.append(teacher_backbone(degraded_data))
        degraded_features = torch.stack(degraded_features, dim=1)  # (B, n_heads, D)

        if distance == 'euclidean':
            head_distances = torch.norm(degraded_features - original_features.unsqueeze(1), dim=-1)
        elif distance == 'cosine':
            head_distances = 1.0 - F.cosine_similarity(
                degraded_features, original_features.unsqueeze(1).expand_as(degraded_features), dim=-1)
        else:
            raise ValueError(f"Unsupported head distance: {distance}")

        selected_head_idx = head_distances.argmax(dim=1)
        selected_teacher_maps = teacher_maps[torch.arange(B, device=teacher_maps.device), selected_head_idx]
        return selected_teacher_maps, selected_head_idx, head_distances

    def get_router_scores(self, images):
        """Router scores (B, N) for a batch of images."""
        base_x = self.patch_embed(self.patchify(images).flatten(2))
        return self.router_scores(base_x)

    def patchify(self, images):
        """
        Patchify the images into patches
        images: (B, C, H, W)
        Output: (B, N_patches, C, patch_size, patch_size)
        """
        B, C, H, W = images.shape
        unfold_fn = torch.nn.Unfold(kernel_size=self.dynamic_patch_base_size, stride=self.dynamic_patch_base_size)
        patches_img = unfold_fn(images).transpose(1, 2).contiguous()  # (B, N_patches, C * patch_size^2)
        patches_img = patches_img.view(B, -1, C, self.dynamic_patch_base_size, self.dynamic_patch_base_size)
        return patches_img

    def interpolate_square_embed(self, embed: torch.Tensor, scale_factor: int = 2):
        """
        Bilinearly upscale every patch by `scale_factor` and split it into scale_factor^2 patches of the original size.

        Args:
            embed (torch.Tensor): Input tensor of shape (B, N, C, p, p)
            scale_factor (int): Scaling factor for spatial dimensions. Default: 2

        Returns:
            torch.Tensor: Output tensor of shape (B, N*scale_factor^2, C, p, p)
        """
        B, N, C, p, _ = embed.shape

        x = embed.view(B*N, C, p, p)
        x = F.interpolate(x, scale_factor=scale_factor, mode='bilinear', align_corners=False)

        x = x.view(B, N, C, scale_factor*p, scale_factor*p)
        x = x.permute(0, 1, 3, 4, 2).contiguous()  # (B, N, s*p, s*p, C)
        x = x.reshape(B*N, scale_factor*p, scale_factor*p, C)
        x = x.permute(0, 3, 1, 2)  # (B*N, C, s*p, s*p)

        # Split into s x s patches of size p
        unfold = torch.nn.Unfold(kernel_size=p, stride=p)
        x = unfold(x)  # (B*N, C*p*p, s^2)

        x = x.view(B, N, C, p*p, scale_factor**2)
        x = x.permute(0, 1, 4, 2, 3).contiguous()  # (B, N, s^2, C, p*p)
        x = x.reshape(B, N*(scale_factor**2), C, p, p)

        return x

    def interpolate_pos_encoding(self, pos_embed, npatch, w, h):
        """
        Resize the backbone positional embeddings to the (w // P) x (h // P) patch grid.

        Returns:
            class_pos_embed (1, 1, D), patch_pos_embed (1, npatch, D)
        """
        pos_embed = pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        w0 = w // self.dynamic_patch_base_size
        h0 = h // self.dynamic_patch_base_size
        # we add a small number to avoid floating point error in the interpolation
        # see discussion at https://github.com/facebookresearch/dino/issues/8
        w0, h0 = w0 + self.interpolate_offset, h0 + self.interpolate_offset
        B, N, d = patch_pos_embed.shape
        sqrt_N = math.sqrt(N)
        sx, sy = float(w0) / sqrt_N, float(h0) / sqrt_N
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(sqrt_N), int(sqrt_N), self.emb_dim).permute(0, 3, 1, 2),
            scale_factor=(sx, sy),
            mode="bicubic",
            antialias=False,
        )

        assert int(w0) == patch_pos_embed.shape[-2]
        assert int(h0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, self.emb_dim)
        return class_pos_embed.unsqueeze(0), patch_pos_embed

    def interpolate_patch_pos_encoding_v3(self, original_pos_embed, selected_patch_coords, imgae_size, scale_factor=2):
        """
        Positional embeddings of the subtokens: the backbone positional embeddings are bicubically interpolated to
        the f-times finer grid, and each subtoken takes the embedding at its own location in that grid.

        Args:
            original_pos_embed (torch.Tensor): Backbone positional embeddings (with the CLS entry), (1, 1 + N_pretrain, d)
            selected_patch_coords (torch.Tensor): (row, col) of the selected patches in the base grid, (B, N_selected, 2)
            imgae_size (Tuple[int, int]): input image size (H, W)
            scale_factor (int): subdivision factor f

        Returns:
            torch.Tensor: Positional embeddings of the subtokens, (B, N_selected * f^2, d)
        """
        B, N_selected, _ = selected_patch_coords.shape
        H, W = imgae_size
        h_orig, w_orig = H // self.dynamic_patch_base_size, W // self.dynamic_patch_base_size
        n_patches = h_orig * w_orig
        d = original_pos_embed.shape[-1]

        _, pos_embed_retina = self.interpolate_pos_encoding(original_pos_embed, n_patches, H * scale_factor, W * scale_factor)

        # Offsets of the f x f subtokens inside a selected patch
        dr_dc = torch.stack(torch.meshgrid(
            torch.arange(scale_factor, device=selected_patch_coords.device),
            torch.arange(scale_factor, device=selected_patch_coords.device),
            indexing='ij'
        ), dim=-1).view(-1, 2)  # (f^2, 2)

        scaled_coords = selected_patch_coords * scale_factor
        new_coords = (scaled_coords.unsqueeze(2) + dr_dc.unsqueeze(0).unsqueeze(0))
        new_coords = new_coords.view(B, -1, 2)  # (B, N_selected*f^2, 2)

        # Flattened indices in the fine grid
        h_retina, w_retina = h_orig * scale_factor, w_orig * scale_factor
        indices = new_coords[..., 0] * w_retina + new_coords[..., 1]

        pos_embed_retina = pos_embed_retina.expand(B, -1, -1)
        selected_pos_embed = torch.gather(
            pos_embed_retina,
            1,
            indices.unsqueeze(-1).expand(-1, -1, d)
        )

        return selected_pos_embed


def get_patch_coordinates(topk_idx: torch.Tensor, grid_size: int) -> torch.Tensor:
    """
    Convert flattened patch indices into (row, col) coordinates of a square grid.

    Args:
        topk_idx (torch.Tensor): (B, K) integer patch indices
        grid_size (int): side length of the patch grid (e.g. 16 for a 224x224 image with 14x14 patches)

    Returns:
        torch.Tensor: (B, K, 2) coordinates (row, col)
    """
    if topk_idx.dtype not in [torch.int32, torch.int64]:
        raise ValueError(f"topk_idx must be an integer tensor, got {topk_idx.dtype}")

    rows = topk_idx // grid_size
    cols = topk_idx % grid_size
    return torch.stack([rows, cols], dim=-1)
