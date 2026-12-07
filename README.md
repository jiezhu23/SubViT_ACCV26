# SubViT: Subtoken Vision Transformer for Fine-grained Recognition

<p align="center">
    <a href="https://arxiv.org/abs/2607.09086"><img src="https://img.shields.io/badge/-ACCV%2026-blue"></a>
    <a href="https://arxiv.org/abs/2607.09086"><img src="https://img.shields.io/badge/arXiv-2607.09086-red"></a>
</p>

<p align="center">
  ACCV 2026 (<b>Oral Presentation</b>)<br>
  Jie Zhu, Ivy Zhang, Minchul Kim, and Xiaoming Liu.
</p>

![image](assets/subvit.png)

SubViT represents the discriminative patches of an image with multiple subtokens while keeping the original token
sequence for global context. **Attention-based Token Subdivision (ATS)** takes the top-*K* patches of an attention
map, upsamples each of them by a factor *f*, and splits it into *f* × *f* subtokens, which are added to the
sequence of all base tokens. Training has two stages:

- **Stage 1 (SubViT fine-tuning):** the last two ViT blocks are fine-tuned on ATS sequences whose subdivided patches
  come from the [CLS] attention map of a randomly sampled head.
- **Stage 2 (selection training):** the ViT is frozen. For every image, the head whose top-*K* patches degrade the
  feature the most when dropped gives the teacher map, which is distilled into a lightweight single-map router. At
  inference the router selects the patches without an extra attention forward.

We evaluate SubViT on Generalized Category Discovery (GCD) on the fine-grained datasets of the Semantic Shift
Benchmark, using the training losses of [SelEx](https://github.com/SarahRastegar/SelEx).

## Dependencies

```
conda create -n subvit python=3.10 -y
conda activate subvit
pip install -r requirements.txt
```

The code was tested with Python 3.10 and PyTorch 2.4.1 (CUDA 12.1) on a single 48 GB GPU.
`xformers` is optional: without it, the DINOv2 backbone falls back to standard attention, which may change the
results slightly.

### kmeans_pytorch Installation

As in SelEx, the clustering accuracy monitored during training uses
[kmeans_pytorch](https://github.com/subhadarship/kmeans_pytorch). Install it in the repository root:

```
cd SubViT_ACCV26
git clone https://github.com/subhadarship/kmeans_pytorch
cd kmeans_pytorch
pip install --editable .
```

### Pretrained DINO Models

| Backbone | Checkpoint |
|---|---|
| DINOv1 ViT-B/16 (backbone only) | [dino_vitbase16_pretrain.pth](https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth) |
| DINOv2 ViT-B/14 with registers | [dinov2_vitb14_reg4_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth) |

Put both files in `pretrained_models/dino/`:

```
mkdir -p pretrained_models/dino
wget -P pretrained_models/dino https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth
wget -P pretrained_models/dino https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth
```

## Datasets

We use the fine-grained datasets of the
[Semantic Shift Benchmark (SSB)](https://github.com/sgvaze/osr_closed_set_all_you_need#ssb): CUB-200-2011,
FGVC-Aircraft and Stanford Cars. The SSB class splits (known / novel classes) are included in `data/ssb_splits/`.
The datasets are expected in the following layout:

```
CUB/
└── CUB_200_2011/
    ├── images/
    ├── images.txt
    ├── image_class_labels.txt
    └── train_test_split.txt

fgvc-aircraft-2013b/
└── data/
    ├── images/
    ├── images_variant_trainval.txt
    └── images_variant_test.txt

stanford_cars/
├── cars_train/
├── cars_test/
├── cars_train_annos.mat
└── cars_test_annos_withlabels.mat
```

## Config

Set the dataset roots in `config.py`. The paths of the pretrained models and of the output directory (`outputs/`)
can also be changed there.

The hyperparameters of each dataset and stage are in `configs/{dataset}_stage{1,2}.yaml`. The same configs are used
for both backbones:

| Dataset | *K* (`retina_ratio`) | *f* (`scale_factor`) | `unsupervised_smoothing` | Stage-1 `mask_ratio` |
|---|---|---|---|---|
| CUB | 10% | 2 | 1.0 | 0.0 |
| FGVC-Aircraft | 2% | 2 | 0.5 | 0.0 |
| Stanford Cars | 1% | 2 | 0.9 | 0.1 |

## Scripts

All scripts are run from the repository root. The first argument is the dataset (`cub`, `aircraft` or `scars`), the
backbone is `dinov2` or `dinov1`, and `gpu_id` selects a single GPU.

**Stage 1: SubViT fine-tuning** (200 epochs, SGD with lr 0.1, batch size 128):

```
bash scripts/train_stage1.sh <dataset> <backbone> <gpu_id>
# e.g. bash scripts/train_stage1.sh cub dinov2 0
```

**Stage 2: selection training** (30 epochs, AdamW with lr 1e-4). It starts from the last Stage-1 checkpoint and
trains only the router:

```
bash scripts/train_stage2.sh <dataset> <stage1_checkpoint> <backbone> <gpu_id>
# e.g. bash scripts/train_stage2.sh cub outputs/cub_dinov2_stage1/<timestamp>/checkpoints/model.pt dinov2 0
```

Each run is saved to `outputs/{dataset}_{backbone}_stage{1,2}/<timestamp>/`, with tensorboard logs and loss curves
in the run directory and the weights in `checkpoints/`:

- `model.pt`, `model_proj_head.pt`, `model_patch_embed.pt`: the last checkpoint (ViT, projection head, ATS patcher
  with the router).
- `model_best.pt`, `model_proj_head_best.pt`, `model_patch_embed_best.pt`: the best checkpoint. In Stage 1 it has the
  best *Old* accuracy on the test split, as in SelEx; in Stage 2 the ViT is unchanged and the router has the best
  top-*K* recall of the teacher maps.

The scripts also write the console output to `outputs/logs/`.

## Evaluation

At the end of training, both checkpoints are evaluated with semi-supervised k-means (SS-k-means):

```
Reports for the best checkpoint:
Reports for the last checkpoint:
```

A checkpoint can also be evaluated separately. `stage` selects the config (`configs/{dataset}_stage{stage}.yaml`) and
`use_best_model` chooses between `model_best.pt` and `model.pt`:

```
bash scripts/eval.sh <dataset> <checkpoint> <stage> <backbone> <use_best_model> <gpu_id>
# e.g. bash scripts/eval.sh cub outputs/cub_dinov2_stage2/<timestamp>/checkpoints/model.pt 2 dinov2 True 0
```

The evaluation extracts the [CLS] features of all training images, fits SS-k-means with the labelled images as
anchors, and reports the clustering accuracy on the unlabelled training images. `Train ACC Unlabelled_v2`
(All / Old / New) is the metric reported in our paper (All / Known / Novel) and in prior work. Stage-2 checkpoints
select the subdivided patches with the router; Stage-1 checkpoints use the attention map of a randomly sampled head,
so their accuracy depends slightly on the sampled heads.

To inspect the selected patches, set `backbone.debug_vis: true` in the config. Every forward pass then saves the
images with their subdivided patches highlighted to `rp_vis/` in the working directory.

## Results

GCD accuracy (%) on the SSB fine-grained datasets (Table 1 of the paper). ViT: standard tokenization with SelEx,
as reported in SelEx.

| Backbone | Method | CUB (All / Known / Novel) | FGVC-Aircraft | Stanford Cars | Average |
|---|---|---|---|---|---|
| DINOv1 | ViT | 73.6 / 75.3 / 72.8 | 57.1 / 64.7 / 53.3 | 58.5 / 75.6 / 50.3 | 63.0 / 71.9 / 58.8 |
| DINOv1 | **SubViT** | **75.7 / 76.4 / 75.4** | **57.5** / 64.1 / **54.2** | **59.3 / 76.0 / 52.1** | **64.2 / 72.2 / 60.6** |
| DINOv2 | ViT | 87.4 / 85.1 / 88.5 | 79.8 / **82.3** / 78.6 | 82.2 / 93.7 / 76.7 | 83.1 / 87.0 / 81.3 |
| DINOv2 | **SubViT** | **91.8 / 86.3 / 94.6** | **80.8** / 81.3 / **80.5** | **83.8 / 94.9 / 78.5** | **85.5 / 87.5 / 84.7** |

## Code Structure

```
├── config.py                         # dataset, pretrained model and output paths
├── configs/                          # {dataset}_stage{1,2}.yaml
├── scripts/                          # train_stage1.sh, train_stage2.sh, eval.sh
├── data/                             # SSB datasets and class splits
├── models/
│   ├── __init__.py                   # SubViT wrapper (ViT + ATS patcher)
│   ├── retina_transformer.py         # DINOv1 ViT-B/16 taking ATS token sequences
│   ├── retina_transformer2.py        # DINOv2 ViT-B/14 (registers) taking ATS token sequences
│   └── patching/
│       ├── ats_patcher.py            # Attention-based Token Subdivision and Stage-2 teacher maps
│       ├── attention_predictor.py    # single-map router
│       └── visualization.py          # selected-patch visualization
├── methods/
│   ├── contrastive_training/
│   │   └── contrastive_training.py   # Stage-1 and Stage-2 training
│   └── clustering/
│       ├── evaluate.py               # SS-k-means evaluation
│       └── faster_mix_k_means_pytorch.py
└── project_utils/                    # logging and clustering accuracy
```

## <a name="cite"/> :clipboard: Citation

If you use this code in your research, please consider citing our paper:

```
@inproceedings{zhu2026subvit,
  title     = {Subtoken Vision Transformer for Fine-grained Recognition},
  author    = {Zhu, Jie and Zhang, Ivy and Kim, Minchul and Liu, Xiaoming},
  booktitle = {Asian Conference on Computer Vision (ACCV)},
  year      = {2026}
}
```

## Acknowledgements

The codebase is built on [SelEx](https://github.com/SarahRastegar/SelEx) and
[GCD](https://github.com/sgvaze/generalized-category-discovery). The backbones come from
[DINO](https://github.com/facebookresearch/dino) and [DINOv2](https://github.com/facebookresearch/dinov2).

## License

This project is released under the [MIT License](LICENSE). Code derived from DINO and DINOv2 remains under the
Apache License 2.0.
