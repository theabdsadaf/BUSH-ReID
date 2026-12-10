# Efficiency measurements

The loaded DINOv3 ViT-S/16 backbone contains 21,601,152 parameters. The classification head is separate. Temporal pooling produces 384 features per student clip. The PSTA cache contains 1,024 features per tracklet.

One forward pass at batch size one and 256 × 128 resolution produced the following counts using PyTorch 2.9.1 CPU FP32, math SDPA and `FlopCounterMode`. The counter assigns two operations to a multiply-add and counts supported operators.

| Model | Frames | Forward GFLOPs |
|---|---:|---:|
| Student | 4 | 24.20 |
| Student | 8 | 48.40 |
| PSTA | 8 | 74.69 |

The native comparison uses four student frames and eight teacher frames. The equal-frame comparison uses eight frames for each. The [measurement script](count_ops.py) takes paths to both pinned upstream source trees and both authorized state dictionaries. [Machine-readable measurements](cpu-operator-count.json)
