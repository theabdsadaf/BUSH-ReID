"""Embed an ordered list of frames from one authorized tracklet."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backbone", required=True, type=Path, help="Pinned DINOv3 checkout"
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--frames", choices=(4, 8), type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "images", nargs="+", type=Path, help="Tracklet images in temporal order"
    )
    args = parser.parse_args()
    sys.path[:0] = [str(args.backbone), str(Path(__file__).resolve().parents[1])]
    from dinov3.hub.backbones import dinov3_vits16
    from models.student import encode

    model = dinov3_vits16(pretrained=False)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    model.to(args.device).eval()
    tf = transforms.Compose(
        [
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    clips = []
    for i in np.linspace(0, len(args.images) - 1, args.frames).round().astype(int):
        with Image.open(args.images[i]) as im:
            clips.append(tf(im.convert("RGB")))
    with torch.inference_mode():
        z = F.normalize(encode(model, torch.stack(clips)[None].to(args.device)), dim=1)
    with args.output.open("xb") as out:
        np.save(out, z.cpu().numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
