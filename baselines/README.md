# Controlled MARS pilot

The 06C script trained five variants for 20 epochs at 471 steps per epoch with four frames, seed 468, a shared initial backbone and a peak learning rate of 0.00003. Before each variant, the script restores the same initial backbone, resets the seeds and constructs a fresh classification head and AdamW optimizer. The epoch-indexed sampler is shared across variants. The table contains final-epoch validation measurements. This pilot used a different schedule and branch weighting from the final E100 runs.

| Variant | Training objective |
|---|---|
| E0 | Clean classification and triplet loss |
| E1 | E0 with clean PSTA similarity distillation |
| M0 | Clean and masked task losses |
| M1 | M0 with clean and masked similarity distillation |
| E3 | M0 with clean similarity distillation and mask-guided relational margins |

[Validation measurements](../ablation/mars_06c_validation.csv)
