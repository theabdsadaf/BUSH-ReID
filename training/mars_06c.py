"""MARS 06C pilot. Adapted from the original training program for local filesystem I/O."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


def train(args, localdir):
    import numpy as np
    import torch

    ROOT = args.inputs
    localstate = localdir / "resume.pt"
    localreport = localdir / "report.json"

    from local_storage import storage

    check_space, inventory, read_local, save_local = storage(args.output)

    for name, h in [
        (
            "unified_teacher/v2_split.json",
            "b987e8dc0f51aad6b9921360db23685a47690bd072f7f32494efa87be79a3895",
        ),
        (
            "datasets/mars_tracklet_manifest.json",
            "9bd4961b12b88882bf3ced6e9a505a767002f1a97aae43179256296fdcb95173",
        ),
    ]:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == h, name
    split = json.loads((ROOT / "unified_teacher/v2_split.json").read_text())
    manifest = json.loads((ROOT / "datasets/mars_tracklet_manifest.json").read_text())[
        "train"
    ]
    byid = {int(r["tracklet_id"]): r for r in manifest}
    ids = sorted(map(int, split["train_tracklet_ids"]))
    assert len(ids) == 7551 and len(set(ids)) == len(ids)
    records = [byid[i] for i in ids]
    lookup = {t: i for i, t in enumerate(ids)}
    pid = np.array([int(r["person_id"]) for r in records])
    cam = np.array([int(r["camera_id"]) for r in records])
    assert len(np.unique(pid)) == 563
    assert not set(pid) & {
        int(byid[int(i)]["person_id"]) for i in split["val_tracklet_ids"]
    }
    torch.set_num_threads(2)
    names = ["psta"]
    matrices = []
    hashes = {}
    import shutil, time

    local_cache = localdir / "psta_shards"
    local_cache.mkdir(parents=True, exist_ok=True)
    print("Loading PSTA only (86 expected shards)...", flush=True)
    for name, d in zip(names, [1024]):
        table = torch.empty(len(ids), d)
        seen = set()
        shards = sorted((ROOT / "embeddings" / name).glob("train_*.pt"))
        assert shards, name
        for j, path in enumerate(shards, 1):
            local = local_cache / path.name
            if not local.exists() or local.stat().st_size != path.stat().st_size:
                tmp = local.with_suffix(".partial")
                shutil.copyfile(path, tmp)
                tmp.replace(local)
            if j == 1 or j % 10 == 0 or j == len(shards):
                print(f"PSTA shard {j}/{len(shards)}", flush=True)
            x = torch.load(local, map_location="cpu", weights_only=True)
            assert x["teacher"] == name and x["split"] == "train"
            assert len(x["tracklet_ids"]) == len(x["embeddings"])
            for tid, v in zip(x["tracklet_ids"], x["embeddings"]):
                i = lookup.get(int(tid))
                if i is None:
                    continue
                assert (
                    i not in seen
                    and v.numel() == d
                    and torch.isfinite(v).all()
                    and v.norm() > 0
                ), (name, tid)
                table[i] = torch.nn.functional.normalize(v.float().reshape(-1), dim=0)
                seen.add(i)
        assert len(seen) == len(ids), (name, len(seen))
        hashes[name] = hashlib.sha256(table.numpy().tobytes()).hexdigest()
        matrices.append(table)
        print(name, "verified", len(seen), "rows", flush=True)

    import os, sys, time, subprocess, zipfile, shutil
    from PIL import Image
    from torchvision import transforms
    from torch.utils.data import Dataset, DataLoader
    import torch.nn.functional as F

    assert torch.cuda.is_available(), "Select GPU runtime"
    W = args.output
    W.mkdir(parents=True, exist_ok=True)
    print("Output directory:", W, flush=True)
    SHA = "08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d"

    def sha(p):
        with open(p, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    p = ROOT / "teachers/checkpoint_backup/dinov3/dinov3_vits16.pth"
    assert sha(p) == SHA
    repo = args.backbone
    commit = "6876159a11b4df116f30f667f8c9888617df0751"
    assert (
        subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        == commit
    )
    sys.path.insert(0, str(repo))
    from dinov3.hub.backbones import dinov3_vits16

    model = dinov3_vits16(pretrained=False)
    model.load_state_dict(
        torch.load(p, map_location="cpu", weights_only=True), strict=True
    )
    model.cuda()

    torch.backends.cuda.matmul.allow_tf32 = False

    def sample(seq, n):
        return [seq[i] for i in np.linspace(0, len(seq) - 1, n).round().astype(int)]

    base = args.frames_root / "bbox_train"

    def row(r):
        ns = [Path(x).name for x in r["sampled_frames"]]
        assert ns
        return (
            [base / n[:4] / n for n in ns],
            int(r["person_id"]),
            int(r["camera_id"]),
        )

    val_ids = list(map(int, split["val_query_tracklet_ids"])) + list(
        map(int, split["val_gallery_tracklet_ids"])
    )
    vr = [row(byid[i]) for i in val_ids]
    nq = len(split["val_query_tracklet_ids"])
    rs = [row(r) for r in records]
    needed = {p for seq, _, _ in rs + vr for p in sample(seq, 4)}
    missing = {p.name: p for p in needed if not p.exists()}
    if missing:
        with zipfile.ZipFile(
            args.frames_archive or ROOT / "datasets/downloads/mars_kaggle.zip"
        ) as z:
            found = {}
            for i in z.infolist():
                n = Path(i.filename).name
                if n in missing and not i.is_dir():
                    priority = int("bbox_train" in Path(i.filename).parts)
                    if n not in found or priority > found[n][0]:
                        found[n] = (priority, i)
                    elif priority == found[n][0]:
                        raise ValueError("Ambiguous archive member " + n)
            assert set(found) == set(missing), "Missing MARS frames"
            assert (
                shutil.disk_usage(args.frames_root).free
                > sum(i.file_size for _, i in found.values()) + 1024**3
            )
            for n, (_, i) in found.items():
                dest = missing[n]
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".partial")
                with z.open(i) as a, open(tmp, "wb") as b:
                    shutil.copyfileobj(a, b)
                os.replace(tmp, dest)
    assert all(p.exists() for p in needed)
    tf = transforms.Compose(
        [
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    class DS(Dataset):
        def __init__(self, rs, n):
            self.rs = rs
            self.n = n

        def __len__(self):
            return len(self.rs)

        def __getitem__(self, i):
            out = []
            for p in sample(self.rs[i][0], self.n):
                with Image.open(p) as im:
                    out.append(tf(im.convert("RGB")))
            return torch.stack(out)

    import random, math
    import torch.utils.checkpoint
    from torch import nn
    from torch.utils.data import Sampler

    EPOCHS = 20
    STEPS = 471
    SEED = 468
    labels = np.searchsorted(np.unique(pid), pid)

    class TrainDS(DS):
        def __getitem__(self, i):
            x = super().__getitem__(i)
            if random.random() < 0.5:
                x = x.flip(-1)
            return x, int(labels[i]), i

    class PK(Sampler):
        def __init__(self, e):
            self.e = e

        def __len__(self):
            return STEPS

        def __iter__(self):
            rng = random.Random(SEED + self.e * 100003)
            groups = {i: np.flatnonzero(labels == i).tolist() for i in range(563)}
            for _ in range(STEPS):
                batch = []
                for i in rng.sample(list(groups), 8):
                    g = groups[i]
                    batch += rng.sample(g, 2) if len(g) >= 2 else rng.choices(g, k=2)
                rng.shuffle(batch)
                yield batch

    def encode(x):
        b, t = x.shape[:2]
        with torch.autocast("cuda", dtype=torch.float16):
            f = torch.cat(
                [
                    model.forward_features(c)["x_norm_clstoken"]
                    for c in x.flatten(0, 1).split(32)
                ]
            )
        return f.float().reshape(b, t, -1).mean(1)

    def mask(x, g):
        b, t = x.shape[:2]
        h, w = x.shape[-2:]
        count = (h // 16) * (w // 16)
        idx = torch.rand(b, count, generator=g, device=x.device).argsort(1)[
            :, : count // 4
        ]
        m = torch.ones(b, count, device=x.device)
        m.scatter_(1, idx, 0)
        return x * m.reshape(b, 1, 1, h // 16, w // 16).repeat_interleave(
            16, -2
        ).repeat_interleave(16, -1)

    def trip(z, y):
        d = torch.cdist(z, z)
        same = y[:, None] == y[None, :]
        pos = same & ~torch.eye(len(y), device=y.device, dtype=torch.bool)
        return F.relu(
            d.masked_fill(~pos, -1).max(1).values
            - d.masked_fill(same, 10).min(1).values
            + 0.3
        ).mean()

    def margins(sim, y):
        same = y[:, None] == y[None, :]
        pos = same & ~torch.eye(len(y), device=y.device, dtype=torch.bool)
        neg = ~same
        valid = pos[:, :, None] & neg[:, None, :]
        return (sim[:, :, None] - sim[:, None, :])[valid]

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = [[], []]
        g = torch.Generator(device="cuda").manual_seed(991)
        for x in DataLoader(DS(vr, 4), batch_size=4, num_workers=2, pin_memory=True):
            x = x.cuda()
            out[0].append(F.normalize(encode(x), dim=1).cpu())
            out[1].append(F.normalize(encode(mask(x, g)), dim=1).cpu())
        p = np.array([r[1] for r in vr])
        c = np.array([r[2] for r in vr])
        result = {}
        for key, parts in zip(["clean", "masked25"], out):
            z = torch.cat(parts)
            sim = (z[:nq] @ z[nq:].T).numpy()
            r1 = []
            ap = []
            for i in range(nq):
                order = np.argsort(-sim[i], kind="stable")
                order = order[~((p[nq:][order] == p[i]) & (c[nq:][order] == c[i]))]
                hit = p[nq:][order] == p[i]
                ranks = np.flatnonzero(hit) + 1
                assert len(ranks)
                r1.append(bool(hit[0]))
                ap.append(np.mean(np.arange(1, len(ranks) + 1) / ranks))
            result[key] = {
                "rank1": 100 * float(np.mean(r1)),
                "mAP": 100 * float(np.mean(ap)),
            }
        return result

    initial = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    tables = [v.cuda() for v in matrices]
    assert hashes == {
        "psta": "d9c318efe1d54df81ca5284e00d6b789a5ac26ab4cc4d6c9631ef5d76c6f53a3"
    }
    variants = [
        ("E0", None, "clean"),
        ("E1", 0, "raw"),
        ("M0", None, "masked"),
        ("M1", 0, "raw_masked"),
        ("E3", 0, "bush"),
    ]
    recipe = {
        "epochs": EPOCHS,
        "steps": STEPS,
        "seed": SEED,
        "resolution": [256, 128],
        "frames": 4,
        "chunk": 32,
        "workers": 2,
        "checkpointing": False,
        "pretrained_sha": SHA,
        "cache_hashes": hashes,
        "variants": variants,
        "loss": "original fixed sensitivity pilot",
        "lr": 3e-5,
        "warmup": 3,
    }
    # JSON normalization for stable resume comparisons.
    recipe = json.loads(json.dumps(recipe))
    out = W / "report.json"
    state = W / "resume.pt"

    def save_json(report):
        tmp = W / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        os.replace(tmp, out)

    report = (
        json.loads(out.read_text())
        if out.exists()
        else {"recipe": recipe, "variants": {}}
    )
    assert report["recipe"] == recipe
    for variant, j, mode in variants:
        print("Starting or resuming", variant, flush=True)
        history = report["variants"].get(variant, [])
        if len(history) == EPOCHS:
            assert (W / (variant + "_final.pt")).exists(), "Completed model missing"
            continue
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model.load_state_dict(initial)
        head = nn.Linear(384, 563).cuda()
        params = list(model.parameters()) + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda")
        if state.exists():
            ck = torch.load(state, map_location="cpu", weights_only=True)
            assert ck["recipe"] == recipe
            if ck["variant"] == variant:
                model.load_state_dict(ck["model"])
                head.load_state_dict(ck["head"])
                opt.load_state_dict(ck["optimizer"])
                scaler.load_state_dict(ck["scaler"])
                history = ck["history"]
            elif history:
                raise RuntimeError("Resume state mismatch")
        elif history:
            raise RuntimeError("Missing resume state")
        if len(history) == EPOCHS and not (W / (variant + "_final.pt")).exists():
            final_tmp = W / (variant + "_final.tmp")
            torch.save(
                {
                    "recipe": recipe,
                    "variant": variant,
                    "model": model.state_dict(),
                    "head": head.state_dict(),
                    "history": history,
                },
                final_tmp,
            )
            os.replace(final_tmp, W / (variant + "_final.pt"))
        report["variants"][variant] = history
        save_json(report)
        for e in range(len(history) + 1, EPOCHS + 1):
            random.seed(SEED + e)
            torch.manual_seed(SEED + e)
            torch.cuda.manual_seed_all(SEED + e)
            g = torch.Generator(device="cuda").manual_seed(SEED + e)
            model.train()
            head.train()
            opt.param_groups[0]["lr"] = (
                3e-5 * e / 3
                if e <= 3
                else 1e-6 + 29e-6 * (1 + math.cos(math.pi * (e - 4) / 16)) / 2
            )
            sums = np.zeros(4)
            skipped = 0
            start = time.time()
            for step, (x, y, rows) in enumerate(
                DataLoader(
                    TrainDS(rs, 4),
                    batch_sampler=PK(e),
                    num_workers=2,
                    pin_memory=True,
                    generator=torch.Generator().manual_seed(SEED + e),
                ),
                1,
            ):
                x = x.cuda()
                y = y.cuda()
                rows = rows.cuda()
                opt.zero_grad(set_to_none=True)
                f = encode(x)
                z = F.normalize(f, dim=1)
                sim = z @ z.T
                task = F.cross_entropy(head(f), y) + trip(z, y)
                kd = sim.new_zeros(())
                extra = kd
                if j is not None:
                    t = tables[j][rows] @ tables[j][rows].T
                    kd = F.mse_loss(sim, t)
                if mode in ("masked", "raw_masked", "bush"):
                    fr = encode(mask(x, g))
                    zr = F.normalize(fr, dim=1)
                    sr = zr @ zr.T
                    task = (task + F.cross_entropy(head(fr), y) + trip(zr, y)) / 2
                    if mode == "raw_masked":
                        extra = F.mse_loss(sr, t)
                    elif mode == "bush":
                        mc = margins(sim, y).detach()
                        mr = margins(sr, y)
                        mt = margins(t, y).detach()
                        valid = mt > 0
                        sensitivity = (mc - mr.detach()).clamp(0, 2)
                        target = torch.maximum(mc.clamp_min(0), mt).clamp_max(2)
                        weight = valid.float() * (1 + sensitivity)
                        extra = (
                            weight * F.relu(target - mr).square()
                        ).sum() / weight.sum().clamp_min(1)
                    kd = (kd + extra) / 2
                loss = task + kd
                assert torch.isfinite(loss)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                old = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                skipped += int(scaler.get_scale() < old)
                sums += [loss.item(), task.item(), kd.item(), extra.item()]
                if step % 100 == 0:
                    print(
                        f"{variant} epoch {e}/{EPOCHS} step {step}/{STEPS} elapsed {time.time() - start:.1f}s",
                        flush=True,
                    )
            entry = {
                "epoch": e,
                "loss": (sums / STEPS).tolist(),
                "amp_skips": skipped,
                "validation": evaluate(),
                "seconds": time.time() - start,
            }
            history.append(entry)
            tmp = W / "resume.tmp"
            torch.save(
                {
                    "recipe": recipe,
                    "variant": variant,
                    "history": history,
                    "model": model.state_dict(),
                    "head": head.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                },
                tmp,
            )
            os.replace(tmp, state)
            if e == EPOCHS:
                final_tmp = W / (variant + "_final.tmp")
                torch.save(
                    {
                        "recipe": recipe,
                        "variant": variant,
                        "model": model.state_dict(),
                        "head": head.state_dict(),
                        "history": history,
                    },
                    final_tmp,
                )
                os.replace(final_tmp, W / (variant + "_final.pt"))
            report["variants"][variant] = history
            save_json(report)
            print(variant, entry, flush=True)
        del opt, head, scaler, params
        torch.cuda.empty_cache()
    report["limitations"] = [
        "Fixed sensitivity pilot, not learned utility controller",
        "Single seed; small source validation; no official tests",
        "Pixel masking, no physical pruning",
        "One rolling recovery checkpoint plus five final model checkpoints",
        "Screening, not proof of novelty",
    ]
    save_json(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "frames-root", "backbone", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--frames-archive",
        type=Path,
        help="Existing MARS ZIP to read when frames are missing",
    )
    args = parser.parse_args()
    if sys.platform != "linux" or sys.flags.optimize:
        parser.error(
            "Use Linux with normal Python assertions enabled for the historical training program"
        )
    import fcntl

    args.output.mkdir(parents=True, exist_ok=True)
    args.frames_root.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / ".lock").open("a") as lock,
        tempfile.TemporaryDirectory() as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, Path(tmp))
