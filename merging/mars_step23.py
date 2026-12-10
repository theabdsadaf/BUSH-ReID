"""Rebuild the recorded MARS step-23 merge from the four original checkpoints."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import torch

SOURCES = (
    (70, "939a7b1c1a373d8586ddcd57fc4a6985", 0.23915758728981018),
    (100, "374cceae545bc15f2251137caf85a347", 0.2237420678138733),
    (105, "934b1e68c61388562ac6ab4e77eda170", 0.2613895535469055),
    (150, "95a1565d4609300de48166486a4f5b83", 0.2757108211517334),
)


def merge(paths):
    merged = {}
    dtypes = {}
    recipe = None
    for path, (epoch, md5, weight) in zip(paths, SOURCES, strict=True):
        with path.open("rb") as source:
            if hashlib.file_digest(source, "md5").hexdigest() != md5:
                raise ValueError(f"Source checksum differs at E{epoch}")
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        actual = ck.get("epoch")
        if actual is None:
            actual = ck["history"][-1]["epoch"]
        if int(actual) != epoch:
            raise ValueError(f"Unexpected source epoch {actual}")
        if epoch == 100:
            recipe = ck["recipe"]
        for section in ("model", "head"):
            state = ck[section]
            if section not in merged:
                merged[section] = {}
                dtypes[section] = {}
            elif state.keys() != merged[section].keys():
                raise ValueError(f"Parameter keys differ at E{epoch}")
            for k, v in state.items():
                if not torch.isfinite(v).all():
                    raise ValueError(f"Non-finite tensor {k}")
                if k not in merged[section]:
                    dtypes[section][k] = v.dtype
                    merged[section][k] = (
                        v.float() * weight if v.is_floating_point() else v.clone()
                    )
                else:
                    a = merged[section][k]
                    if a.shape != v.shape or dtypes[section][k] != v.dtype:
                        raise ValueError(f"Incompatible tensor {k}")
                    if v.is_floating_point():
                        a.add_(v.float() * weight)
                    elif not torch.equal(a, v):
                        raise ValueError(f"Non-floating buffer differs: {k}")
    for section, state in merged.items():
        for k, v in state.items():
            state[k] = v.to(dtypes[section][k])
    return dict(
        **merged,
        recipe=recipe,
        source_epochs=[x[0] for x in SOURCES],
        merging_coefficients=[x[2] for x in SOURCES],
        optimization_step=23,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "sources",
        type=Path,
        nargs=4,
        metavar="CHECKPOINT",
        help="E70 E100 E105 E150, in order",
    )
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    result = merge(args.sources)
    with args.output.open("xb") as out:
        torch.save(result, out)
