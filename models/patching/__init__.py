from .ats_patcher import ATSPatcher
from .attention_predictor import AttentionPredictor


def make_patch_embed(patch_config):
    return ATSPatcher(
        dynamic_patch_base_size=patch_config.dynamic_patch_base_size,
        emb_dim=patch_config.emb_dim,
        patch_config=patch_config,
    )
