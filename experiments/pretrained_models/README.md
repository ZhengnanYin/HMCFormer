# Pretrained models

[HMCFormer_x2.pth](HMCFormer_x2.pth) contains the released ×2 model weights under the BasicSR `params` key. Use strict loading for evaluation with the ×2 architecture.

The ×3 and ×4 training configurations use the following initialization from the HMCFormer root:

```yaml
path:
  pretrain_network_g: experiments/pretrained_models/HMCFormer_x2.pth
  param_key_g: params
  strict_load_g: false
  resume_state: null
```

BasicSR loads tensors with matching names and shapes. The reconstruction convolution has 12 output channels at ×2, 27 at ×3 and 48 at ×4. Its weight and bias are initialized by the target model. Each new run starts its own optimizer and learning-rate schedule.
