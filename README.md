# HMCFormer

PyTorch implementation of **HMCFormer: An Efficient Hybrid Mamba-Cross Transformer for Image Super-Resolution**, accepted by IEEE Transactions on Circuits and Systems for Video Technology (TCSVT).

HMCFormer uses local Transformer features to condition a Mamba state update before scanning. Windowed cross-attention then retrieves the propagated features. This release includes the main model and single-GPU BasicSR training configurations for ×2, ×3 and ×4 bicubic super-resolution.

## Setup

Use a Linux environment with an NVIDIA GPU, CUDA-enabled PyTorch and a matching torchvision build. Run these commands from a directory that will contain both repositories.

```bash
git clone https://github.com/ZhengnanYin/HMCFormer.git
git clone https://github.com/XPixelGroup/BasicSR.git
cp HMCFormer/basicsr/archs/hmcformer_main_arch.py BasicSR/basicsr/archs/
mkdir -p BasicSR/options/train
cp -r HMCFormer/options/train/HMCFormer BasicSR/options/train/
cd BasicSR
python -m pip install -e .
python -m pip install timm einops lmdb tensorboard
python -m pip install mamba-ssm --no-build-isolation
```

The Mamba selective-scan extension must support the installed PyTorch and CUDA versions. To check registration and the ×2 forward pass before training, run this from the BasicSR root.

```bash
python - <<'PY'
import torch
from basicsr.archs import build_network

model = build_network(dict(type='HMCFormer', upscale=2)).cuda().eval()
with torch.inference_mode():
    sr = model(torch.zeros(1, 3, 64, 64, device='cuda'))
assert sr.shape == (1, 3, 128, 128)
print('Output shape:', tuple(sr.shape))
PY
```

## Data

Prepare matching DIV2K HR and bicubic LR training patches in BasicSR LMDB format. Put each scale's LR patches in a separate database. HR and LR databases must use matching sample keys. The YAML files expect the following paths relative to the BasicSR root.

```text
datasets/
  DIV2K_HR_sub_480.lmdb/
  DIV2K_X2_sub_480.lmdb/
  DIV2K_X3_sub_480.lmdb/
  DIV2K_X4_sub_480.lmdb/
  Set5/{GTmod12,LRbicx2,LRbicx3,LRbicx4}/
  Set14/{GTmod12,LRbicx3,LRbicx4}/
```

For disk-based validation, use matching filenames for each HR/LR pair or set the dataset's filename template to match your naming scheme. To use existing datasets elsewhere, edit the corresponding `dataroot_gt` and `dataroot_lq` entries.

## Training

From the BasicSR root, run the command for the desired scale.

```bash
python basicsr/train.py -opt options/train/HMCFormer/train_HMCFormer_x2.yml
python basicsr/train.py -opt options/train/HMCFormer/train_HMCFormer_x3.yml
python basicsr/train.py -opt options/train/HMCFormer/train_HMCFormer_x4.yml
```

| Scale | LR crop | HR crop | Batch per GPU | Validation datasets | Validation interval |
| --- | --- | --- | ---: | --- | ---: |
| ×2 | 64 × 64 | 128 × 128 | 12 | Set5 | 1,000 |
| ×3 | 64 × 64 | 192 × 192 | 18 | Set5, Set14 | 5,000 |
| ×4 | 64 × 64 | 256 × 256 | 18 | Set5, Set14 | 1,000 |

All three release configurations train from scratch for 500,000 iterations with L1 loss and AdamW. The initial learning rate is 0.0005 and halves at 250k, 400k, 450k and 475k iterations. Validation reports Y-channel PSNR and SSIM after cropping a border equal to the upscale factor. The original ×3 project configuration referenced a local initialization checkpoint, and the original ×4 configuration resumed a local training state. Both paths are cleared in this release.

## Acknowledgments

The training pipeline uses [BasicSR](https://github.com/XPixelGroup/BasicSR). The selective-scan kernel is provided by [Mamba](https://github.com/state-spaces/mamba).
