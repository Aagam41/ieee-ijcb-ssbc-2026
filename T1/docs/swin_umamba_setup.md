# Swin Transformer setup

This project uses a plain Swin Transformer encoder loaded via `timm`.
No Mamba kernels or custom repos are required.

The encoder is built automatically — just make sure `timm` is installed
(see `requirements.txt`).

## Verifying the encoder loads correctly

```python
from models.swin_umamba import SwinEncoder
m = SwinEncoder(variant="tiny", pretrained=True)
print(m.channels)       # [96, 192, 384, 768] for tiny
```

## Variants

| Config value | timm model name |
|---|---|
| `tiny` | `swin_tiny_patch4_window7_224` |
| `small` | `swin_small_patch4_window7_224` |
| `base` | `swin_base_patch4_window7_224` |
