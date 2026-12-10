# Checkpoints

The [Duke V2 merge manifest](duke_merge_v2.csv) lists the archive member, optimization step, exact byte length and SHA-256 for each verified state dictionary. Each loaded strictly into the pinned DINOv3 ViT-S/16 student. The checkpoint contains a model state and a separate classification head.

The [research checkpoint manifest](drive-revisions.csv) records the version, absolute epoch, frame count, exact byte length, SHA-256 and MD5 for the ten standalone MARS and Duke checkpoints. Every downloaded file matched both Drive digests. Every model state loaded strictly and produced a finite 384-dimensional feature at the recorded frame count. In an authorized shared folder, select the corresponding checkpoint revision, download it, then compare both file length and SHA-256.

Public download links are pending release approval. If you already hold an authorized copy of the Duke merge archive, extract the specified member outside this repository and compare its SHA-256 with the manifest before loading it with `torch.load(..., map_location="cpu", weights_only=True)`. In PowerShell use `Get-FileHash -Algorithm SHA256 .\best.pt`. On Linux use `sha256sum best.pt`.

The recipe for the upstream student initialization and its checksum appear in the [input guide](../docs/inputs.md).
