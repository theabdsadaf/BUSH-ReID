"""Generate and verify the PSTA teacher cache used in the Duke training runs."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from prepare_duke import prepare

TEACHER_COMMIT = "fd467fa104981a0539262171472d12f605a018d1"
TEACHER_SHA = "8693f754135469cbe7a29725c8e0d10c99faaac3a5446b7feb7f384407772f8e"
DATA_SHA = "d65b748abdbf6a604870f810a07d83050b305cbf0fc7a2371ccc5bcbcbf05048"
TABLE_SHA = "d08a60819703a698a1dfe38d2292dd83ab09e26ffcdc238c2036ba12319100be"


def sample(paths, count):
    return [paths[i] for i in np.linspace(0, len(paths) - 1, count).round().astype(int)]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def data_digest(root, splits):
    digest = hashlib.sha256()
    partitions = [
        ("train", splits["train"], 8),
        ("train_student", splits["train"], 4),
        ("val", splits["validation_query"] + splits["validation_gallery"], 4),
        ("query", splits["query"], 4),
        ("gallery", splits["gallery"], 4),
    ]
    for tag, rows, frames in partitions:
        for row in rows:
            digest.update(
                json.dumps(
                    [tag, row["person_id"], row["camera_id"], len(row["frames"])]
                ).encode()
            )
            for name in sample(row["frames"], frames):
                digest.update(Path(name).name.encode())
                digest.update(bytes.fromhex(sha(root / name)))
    return digest.hexdigest()


class TeacherClips(Dataset):
    def __init__(self, root, records):
        self.root = root
        self.records = records
        self.tf = transforms.Compose(
            [
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        frames = []
        for path in sample(self.records[i]["frames"], 8):
            with Image.open(self.root / path) as im:
                frames.append(self.tf(im.convert("RGB")))
        return torch.stack(frames)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "psta", "weights", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    args = p.parse_args()
    if sha(args.weights) != TEACHER_SHA:
        raise ValueError("Unexpected Duke PSTA checkpoint")
    rev = subprocess.check_output(
        ["git", "-C", str(args.psta), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != TEACHER_COMMIT:
        raise ValueError("Unexpected PSTA source revision")
    splits = prepare(args.root)
    digest = data_digest(args.root, splits)
    if digest != DATA_SHA:
        raise ValueError("Dataset differs from the original Duke run")
    sys.path.insert(0, str(args.psta))
    from models.PSTA import PSTA

    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    teacher = PSTA(
        num_classes=state["classifier.0.weight"].shape[0],
        model_name="resnet50",
        pretrain_choice="none",
        seq_len=8,
    )
    teacher.load_state_dict(state, strict=True)
    teacher.cuda().eval()
    parts = []
    with torch.inference_mode():
        for clips in DataLoader(
            TeacherClips(args.root, splits["train"]),
            batch_size=8,
            num_workers=2,
            pin_memory=True,
        ):
            ids = torch.zeros(len(clips), device="cuda", dtype=torch.long)
            z = teacher(clips.cuda(), ids, ids)[0]
            if (
                z.shape != (len(clips), 1024)
                or not torch.isfinite(z).all()
                or (z.norm(dim=1) == 0).any()
            ):
                raise ValueError("Invalid PSTA output")
            parts.append(F.normalize(z.float(), dim=1).cpu())
    table = torch.cat(parts)
    if hashlib.sha256(table.numpy().tobytes()).hexdigest() != TABLE_SHA:
        raise ValueError(
            "Embedding table differs from the reference run; check CUDA and package versions"
        )
    with args.output.open("xb") as out:
        torch.save(
            dict(
                data_hash=digest,
                teacher_sha=TEACHER_SHA,
                teacher_commit=rev,
                table=table,
            ),
            out,
        )


if __name__ == "__main__":
    main()
