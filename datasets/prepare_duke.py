"""Index an authorized, extracted DukeMTMC-VideoReID copy using the E100 split."""

import argparse
import json
import random
import re
from pathlib import Path


def tracklets(root, split):
    rows = []
    for identity in sorted((root / split).iterdir()):
        if not identity.is_dir() or not identity.name.isdigit():
            continue
        for track in sorted(identity.iterdir()):
            if not track.is_dir():
                continue
            frames = sorted(
                p
                for p in track.rglob("*")
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
            if frames:
                cameras = {int(re.search(r"[cC](\d+)", p.name)[1]) for p in frames}
                if len(cameras) != 1:
                    raise ValueError(f"Mixed cameras in {track}")
                rows.append(
                    dict(
                        person_id=int(identity.name),
                        camera_id=cameras.pop(),
                        frames=[p.relative_to(root).as_posix() for p in frames],
                    )
                )
    return rows


def prepare(root):
    train, query, gallery = (
        tracklets(root, name) for name in ("train", "query", "gallery")
    )
    cameras = {}
    for r in train:
        cameras.setdefault(r["person_id"], set()).add(r["camera_id"])
    if (len(query), len(gallery), len(cameras)) != (702, 2636, 702):
        raise ValueError(
            "Tracklet or identity counts differ from the Duke E100 protocol"
        )
    if set(cameras) & {r["person_id"] for r in query + gallery}:
        raise ValueError("Training and test identities intersect")
    eligible = sorted(p for p, cams in cameras.items() if len(cams) >= 2)
    validation = sorted(random.Random(468).sample(eligible, 70))
    vq, vg = [], []
    for pid in validation:
        group = [r for r in train if r["person_id"] == pid]
        vq.append(group[0])
        vg.extend(group[1:])
    return dict(
        train=[r for r in train if r["person_id"] not in validation],
        validation_query=vq,
        validation_gallery=vg,
        query=query,
        gallery=gallery,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Parent of train, query and gallery")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = prepare(args.root)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f)
