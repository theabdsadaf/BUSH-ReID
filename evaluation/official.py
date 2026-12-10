"""Score a BUSH checkpoint on the original MARS or Duke query/gallery split."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def mars_rows(root, info):
    from scipy.io import loadmat

    names = (info / "test_name.txt").read_text().splitlines()
    tracks = loadmat(info / "tracks_test_info.mat")["track_test_info"]
    query = loadmat(info / "query_IDX.mat")["query_IDX"].ravel().astype(int) - 1
    if (len(tracks), len(query)) != (12180, 1980):
        raise ValueError("Unexpected MARS protocol")
    rows = [
        ([root / n[:4] / n for n in names[int(a) - 1 : int(b)]], int(pid), int(cam))
        for a, b, pid, cam in tracks
    ]
    return rows, query, np.arange(len(rows))


def duke_rows(root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))
    from prepare_duke import tracklets

    q, g = tracklets(root, "query"), tracklets(root, "gallery")
    if (len(q), len(g)) != (702, 2636):
        raise ValueError("Unexpected Duke protocol")
    rows = [
        ([root / f for f in r["frames"]], r["person_id"], r["camera_id"]) for r in q + g
    ]
    return rows, np.arange(len(q)), np.arange(len(q), len(rows))


class Clips(Dataset):
    def __init__(self, rows, n):
        self.rows = rows
        self.n = n
        self.tf = transforms.Compose(
            [
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        frames = self.rows[i][0]
        out = []
        for j in np.linspace(0, len(frames) - 1, self.n).round().astype(int):
            with Image.open(frames[j]) as im:
                out.append(self.tf(im.convert("RGB")))
        return torch.stack(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["mars", "duke"])
    for name in ("root", "backbone", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--info", type=Path, help="MARS official info directory")
    p.add_argument("--frames", type=int, choices=[4, 8], required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--mask-ratio", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=468)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.dataset == "mars" and not args.info:
        p.error("--info is required for MARS")
    sys.path[:0] = [str(args.backbone), str(Path(__file__).resolve().parents[1])]
    from dinov3.hub.backbones import dinov3_vits16
    from models.student import encode, mask_patches
    from evaluation.retrieval import score

    rows, q, g = (
        mars_rows(args.root, args.info)
        if args.dataset == "mars"
        else duke_rows(args.root)
    )
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = dinov3_vits16(pretrained=False)
    model.load_state_dict(ck["model"], strict=True)
    del ck
    model.to(args.device).eval()
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    features = []
    with torch.inference_mode():
        for clips in DataLoader(
            Clips(rows, args.frames), batch_size=args.batch_size, shuffle=False
        ):
            clips = clips.to(args.device)
            if args.mask_ratio:
                clips = mask_patches(clips, generator, args.mask_ratio)
            features.append(F.normalize(encode(model, clips), dim=1).cpu())
    metrics = score(
        torch.cat(features).numpy(), [r[1] for r in rows], [r[2] for r in rows], q, g
    )
    if metrics["valid_queries"] != len(q):
        raise RuntimeError("Valid query count differs from reference")
    result = dict(
        dataset=args.dataset,
        frames=args.frames,
        mask_ratio=args.mask_ratio,
        seed=args.seed,
        batch_size=args.batch_size,
        device=args.device,
        **metrics,
    )
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
