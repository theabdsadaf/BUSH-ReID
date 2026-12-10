# Recorded software versions

The project environment snapshot lists Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, NumPy 2.4.6, SciPy 1.16.3 and Pillow 11.3.0. The student speed-trial report independently records PyTorch 2.14.1+cu130. The snapshot predates the final runs, so version identity across every Colab session remains unverified.

The release checks used Python 3.12.10 and PyTorch 2.9.1+cpu on Windows. CPU checks covered the student forward pass and masking, loss values and gradients, retrieval metrics, and operator counting. Full CUDA training requires a compatible environment.

| Upstream component | Recorded Git revision |
|---|---|
| DINOv3 | `6876159a11b4df116f30f667f8c9888617df0751` |
| PSTA in the Duke E100 recipe | `fd467fa104981a0539262171472d12f605a018d1` |

[DINOv3 source](https://github.com/facebookresearch/dinov3) · [PSTA source](https://github.com/WangYQ9/VideoReID_PSTA)
