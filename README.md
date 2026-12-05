# HMCFormer

PyTorch implementation of **HMCFormer: An Efficient Hybrid Mamba-Cross Transformer for Image Super-Resolution**, accepted by IEEE Transactions on Circuits and Systems for Video Technology (TCSVT).

HMCFormer uses local Transformer features to condition a Mamba state update before scanning. Windowed cross-attention then retrieves the propagated features. This release includes the main model and single-GPU BasicSR training configurations for ×2, ×3 and ×4 bicubic super-resolution.

## Architecture

[![HMCFormer overall architecture](assets/overall_arch.png)](assets/overall_arch.pdf)

The Transformer and Mamba streams exchange features within each hybrid stage. Select a figure to open its full-resolution PDF.

<details>
<summary>Block architecture and cross-attention retrieval</summary>

[![Block architecture and cross-attention retrieval](assets/arch_detail.png)](assets/arch_detail.pdf)

</details>

<details>
<summary>Lightweight Mamba (LiM) scan</summary>

[![LiM channel split and reverse scan](assets/lim.png)](assets/lim.pdf)

</details>

<details>
<summary>Local attribution maps</summary>

[![Local attribution maps comparing HMCFormer with four SR baselines](assets/lam.png)](assets/lam.pdf)

</details>

## Setup

Run from a Linux machine with an NVIDIA GPU. The following is a reference environment for CUDA 11.8. The Mamba selective-scan extension needs a compatible PyTorch/CUDA binary or a matching local CUDA toolkit with `nvcc` for compilation.

```bash
git clone https://github.com/ZhengnanYin/HMCFormer.git
cd HMCFormer
conda env create -f environment.yaml
conda activate hmcformer
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation mamba-ssm==1.2.2
python -m pip install --no-deps -e .
```

Check model registration and ×2 inference before starting a long run.

```bash
python - <<'PYCODE'
import torch
from basicsr.archs import build_network
import hmcformer_main_arch

model = build_network(dict(type='HMCFormer', upscale=2)).cuda().eval()
with torch.inference_mode():
    sr = model(torch.zeros(1, 3, 64, 64, device='cuda'))
assert sr.shape == (1, 3, 128, 128)
print('Output shape:', tuple(sr.shape))
PYCODE
```

## Data and checkpoints

See the [dataset layout](datasets/README.md) for training and validation paths and the [checkpoint guide](experiments/pretrained_models/README.md) for the released ×2 weights and cross-scale initialization.

## Training

From the HMCFormer root, run the command for the desired scale.

```bash
python tools/train.py -opt options/train/HMCFormer/train_HMCFormer_x2.yml
python tools/train.py -opt options/train/HMCFormer/train_HMCFormer_x3.yml
python tools/train.py -opt options/train/HMCFormer/train_HMCFormer_x4.yml
```

| Scale | LR crop | HR crop | Batch per GPU | Validation datasets | Validation interval |
| --- | --- | --- | ---: | --- | ---: |
| ×2 | 64 × 64 | 128 × 128 | 18 | Set5, Set14 | 5,000 |
| ×3 | 64 × 64 | 192 × 192 | 18 | Set5, Set14 | 5,000 |
| ×4 | 64 × 64 | 256 × 256 | 18 | Set5, Set14 | 5,000 |

The ×2 configuration trains from scratch. The ×3 and ×4 configurations initialize matching tensors from [the released ×2 checkpoint](experiments/pretrained_models/HMCFormer_x2.pth) and train their scale-specific reconstruction heads from random initialization. All three configurations use 500,000 iterations, L1 loss and AdamW. The initial learning rate is 0.0005 and halves at 250k, 400k, 450k and 475k iterations. Validation reports Y-channel PSNR and SSIM after cropping a border equal to the upscale factor.

## Acknowledgments

The training pipeline uses [BasicSR](https://github.com/XPixelGroup/BasicSR). The selective-scan kernel is provided by [Mamba](https://github.com/state-spaces/mamba).

## License

The HMCFormer code and training configurations are released under the [MIT License](LICENSE). Third-party dependencies and datasets retain their respective licenses.
