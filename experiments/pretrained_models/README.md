# Pretrained models

The public release currently provides the architecture and training configurations. Official checkpoint downloads have not been published here.

To initialize a same-scale run from your own BasicSR HMCFormer checkpoint, place it in this directory and set the following entries in a copy of the matching training YAML. This example assumes a ×2 checkpoint containing the `params` key.

```yaml
path:
  pretrain_network_g: experiments/pretrained_models/HMCFormer_x2.pth
  param_key_g: params
  strict_load_g: true
  resume_state: null
```

Use a checkpoint with the matching upscale factor because the reconstruction head is scale-specific. A training-state file from the same experiment is needed to resume its optimizer and schedule.
