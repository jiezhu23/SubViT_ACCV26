# -----------------
# Paths used by SubViT. Set the dataset roots before running.
# -----------------
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Fine-grained datasets from the Semantic Shift Benchmark (SSB)
cub_root = '/path/to/CUB'                        # contains CUB_200_2011/
aircraft_root = '/path/to/fgvc-aircraft-2013b'   # contains data/images/
car_root = '/path/to/stanford_cars'              # contains cars_train/, cars_test/, cars_*_annos*.mat

# SSB class splits (known/unknown classes)
osr_split_dir = os.path.join(REPO_ROOT, 'data', 'ssb_splits')

# Pretrained DINO backbones
dinov1_pretrain_path = os.path.join(REPO_ROOT, 'pretrained_models', 'dino', 'dino_vitbase16_pretrain.pth')
dinov2_pretrain_path = os.path.join(REPO_ROOT, 'pretrained_models', 'dino', 'dinov2_vitb14_reg4_pretrain.pth')

# Logs, checkpoints and tensorboard files are written here
exp_root = os.path.join(REPO_ROOT, 'outputs')
