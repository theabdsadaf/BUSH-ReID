"""MARS E150 continuation. Adapted from the original training program for local filesystem I/O."""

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
    from scipy.io import loadmat
    from torchvision import transforms
    from torch.utils.data import Dataset, DataLoader
    import torch.nn.functional as F

    assert torch.cuda.is_available(), "Select GPU runtime"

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
    needed = {p for seq, _, _ in rs + vr for p in seq}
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

    def make_tf():
        return transforms.Compose(
            [
                transforms.Resize((H, WID)),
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
                    out.append(make_tf()(im.convert("RGB")))
            return torch.stack(out)

    import random, math
    import torch.utils.checkpoint
    from torch import nn
    from torch.utils.data import Sampler

    EPOCHS = 150
    STEPS = 471
    SEED = 468
    labels = np.searchsorted(np.unique(pid), pid)

    class TrainDS(DS):
        def __getitem__(self, i):
            if cfg["temporal"] and self.n == 4:
                paths = self.rs[i][0]
                out = []
                for segment in np.array_split(np.arange(len(paths)), 4):
                    index = (
                        random.choice(segment.tolist())
                        if len(segment)
                        else len(paths) - 1
                    )
                    with Image.open(paths[index]) as im:
                        out.append(make_tf()(im.convert("RGB")))
                x = torch.stack(out)
            else:
                x = super().__getitem__(i)
            # Shared photometric parameters across the tracklet, in RGB space.
            from torchvision.transforms import functional as TF

            mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            x = (x * std + mean).clamp(0, 1)
            if random.random() < 0.8:
                b, c, sat, hue = transforms.ColorJitter.get_params(
                    [0.8, 1.2], [0.8, 1.2], [0.8, 1.2], [-0.05, 0.05]
                )[1:]
                x = TF.adjust_brightness(x, b)
                x = TF.adjust_contrast(x, c)
                x = TF.adjust_saturation(x, sat)
                x = TF.adjust_hue(x, hue)
            if random.random() < 0.1:
                x = TF.rgb_to_grayscale(x, num_output_channels=3)
            x = (x - mean) / std
            if cfg["crop"]:
                a, b = random.randrange(21), random.randrange(21)
                x = F.pad(x, (10, 10, 10, 10), mode="replicate")[
                    :, :, a : a + H, b : b + WID
                ]
            if random.random() < 0.5:
                x = x.flip(-1)
            if random.random() < 0.25:
                a, b, h, w, v = transforms.RandomErasing.get_params(
                    x[0], scale=(0.02, 0.15), ratio=(0.3, 3.3), value=[0.0]
                )
                x[:, :, a : a + h, b : b + w] = 0
            return x, int(labels[i]), i

    class PK(Sampler):
        def __init__(self, e):
            self.e = e

        def __len__(self):
            return steps

        def __iter__(self):
            rng = random.Random(SEED + self.e * 100003)
            groups = {i: np.flatnonzero(labels == i).tolist() for i in range(563)}
            for _ in range(steps):
                batch = []
                for i in rng.sample(list(groups), cfg["P"]):
                    g = groups[i]
                    k = cfg["K"]
                    chosen = []
                    if not cfg["cross"]:
                        batch += (
                            rng.sample(g, k) if len(g) >= k else rng.choices(g, k=k)
                        )
                        continue
                    for _ in range(k):
                        remaining = [j for j in g if j not in chosen] or g
                        other = [
                            j
                            for j in remaining
                            if cam[j] not in {cam[q] for q in chosen}
                        ]
                        chosen.append(
                            rng.choice(other if cfg["cross"] and other else remaining)
                        )
                    batch += chosen
                rng.shuffle(batch)
                yield batch

    def encode(x):
        b, t = x.shape[:2]
        with torch.autocast("cuda", dtype=torch.float16):
            f = torch.cat(
                [
                    model.forward_features(c)["x_norm_clstoken"]
                    for c in x.flatten(0, 1).split(chunk)
                ]
            )
        return f.float().reshape(b, t, -1).mean(1)

    def mask(x, g, ratio=0.25):
        b, t = x.shape[:2]
        h, w = x.shape[-2:]
        count = (h // 16) * (w // 16)
        idx = torch.rand(b, count, generator=g, device=x.device).argsort(1)[
            :, : int(count * ratio)
        ]
        m = torch.ones(b, count, device=x.device)
        m.scatter_(1, idx, 0)
        return x * m.reshape(b, 1, 1, h // 16, w // 16).repeat_interleave(
            16, -2
        ).repeat_interleave(16, -1)

    def train_mask(x, g):
        b, t = x.shape[:2]
        h, w = x.shape[-2:]
        gh, gw = h // 16, w // 16
        ratio = random.uniform(0.1, 0.6)
        k = int(gh * gw * ratio)
        score = torch.rand(b, gh * gw, generator=g, device=x.device)
        if random.random() < 0.5:
            yy, xx = torch.meshgrid(
                torch.arange(gh, device=x.device),
                torch.arange(gw, device=x.device),
                indexing="ij",
            )
            cy = torch.randint(gh, (b, 1, 1), generator=g, device=x.device)
            cx = torch.randint(gw, (b, 1, 1), generator=g, device=x.device)
            score = (
                torch.maximum((yy - cy).abs() / gh, (xx - cx).abs() / gw).flatten(1)
                + score * 0.001
            )
        idx = score.argsort(1)[:, :k]
        m = torch.ones(b, gh * gw, device=x.device)
        m.scatter_(1, idx, 0)
        return x * m.reshape(b, 1, 1, gh, gw).repeat_interleave(
            16, -2
        ).repeat_interleave(16, -1)

    def trip(z, y):
        d = torch.cdist(z, z)
        same = y[:, None] == y[None, :]
        pos = same & ~torch.eye(len(y), device=y.device, dtype=torch.bool)
        return F.relu(
            d.masked_fill(~pos, -1).max(1).values
            - d.masked_fill(same, 10).min(1).values
            + cfg["margin"]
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
        for x in DataLoader(
            DS(vr, frames), batch_size=4, num_workers=2, pin_memory=True
        ):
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
            r5 = []
            r10 = []
            ap = []
            for i in range(nq):
                order = np.argsort(-sim[i], kind="stable")
                order = order[~((p[nq:][order] == p[i]) & (c[nq:][order] == c[i]))]
                hit = p[nq:][order] == p[i]
                ranks = np.flatnonzero(hit) + 1
                assert len(ranks)
                r1.append(bool(hit[0]))
                r5.append(ranks[0] <= 5)
                r10.append(ranks[0] <= 10)
                ap.append(np.mean(np.arange(1, len(ranks) + 1) / ranks))
            result[key] = {
                "rank1": 100 * float(np.mean(r1)),
                "rank5": 100 * float(np.mean(r5)),
                "rank10": 100 * float(np.mean(r10)),
                "mAP": 100 * float(np.mean(ap)),
            }
        return result

    counts = [4]

    def sample(seq, n):
        return [seq[i] for i in np.linspace(0, len(seq) - 1, n).round().astype(int)]

    info = ROOT / "datasets/MARS/info"
    names = (info / "test_name.txt").read_text().splitlines()
    rows = loadmat(info / "tracks_test_info.mat")["track_test_info"]
    qi = loadmat(info / "query_IDX.mat")["query_IDX"].ravel().astype(int) - 1
    assert len(rows) == 12180 and len(qi) == 1980
    testbase = args.frames_root / "bbox_test"
    mars = [
        ([testbase / x[:4] / x for x in names[int(a) - 1 : int(b)]], int(pid), int(cam))
        for a, b, pid, cam in rows
    ]
    needed = {p for seq, _, _ in mars for n in counts for p in sample(seq, n)}
    missing = {p.name: p for p in needed if not p.exists()}
    if missing:
        with zipfile.ZipFile(
            args.frames_archive or ROOT / "datasets/downloads/mars_kaggle.zip"
        ) as z:
            found = {}
            for i in z.infolist():
                n = Path(i.filename).name
                if n in missing and not i.is_dir():
                    priority = int("bbox_test" in Path(i.filename).parts)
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

    def metrics(z, rs, q, g):
        pid = np.array([r[1] for r in rs])
        cam = np.array([r[2] for r in rs])
        s = (z[q] @ z[g].T).numpy()
        scores = []
        for j, i in enumerate(q):
            order = g[np.argsort(-s[j], kind="stable")]
            order = order[
                (pid[order] != -1) & ~((pid[order] == pid[i]) & (cam[order] == cam[i]))
            ]
            hits = np.flatnonzero(pid[order] == pid[i])
            if not len(hits):
                continue
            precision = np.arange(1, len(hits) + 1) / (hits + 1)
            scores.append([hits[0] < 1, hits[0] < 5, hits[0] < 10, precision.mean()])
        assert scores
        return dict(
            zip(
                ["rank1", "rank5", "rank10", "map"],
                (100 * np.mean(scores, axis=0)).tolist(),
            ),
            valid_queries=len(scores),
        )

    H, WID, frames, chunk, steps = 256, 128, 4, 32, 471
    cfg = dict(
        lr=2e-5,
        head=1e-4,
        decay=0.75,
        wd=0.05,
        kd=2.0,
        margin=0.3,
        P=8,
        K=2,
        cross=True,
        temporal=True,
        crop=True,
        mask_range=[0.1, 0.6],
        block_probability=0.5,
        color_jitter=True,
        grayscale=0.1,
        erase=0.25,
    )
    assert hashes == {
        "psta": "d9c318efe1d54df81ca5284e00d6b789a5ac26ab4cc4d6c9631ef5d76c6f53a3"
    }
    tables = [v.cuda() for v in matrices]
    recipe = dict(
        version=2,
        config=cfg,
        seed=SEED,
        epochs=150,
        start_epoch=100,
        warmup=3,
        resolution=[H, WID],
        frames=frames,
        steps=steps,
        cache_hashes=hashes,
        pretrained_sha=SHA,
        commit=commit,
        clean_weight=0.7,
        label_smoothing=0.1,
        validation_every=5,
        test_every=25,
        test_protocol="MARS all tracklets, clean, standard AP",
        metadata_hashes={
            x: sha(info / x)
            for x in ["test_name.txt", "tracks_test_info.mat", "query_IDX.mat"]
        },
    )

    @torch.inference_mode()
    def test_mars():
        model.eval()
        out = []
        start = time.time()
        for x in DataLoader(
            DS(mars, frames), batch_size=16, num_workers=2, pin_memory=True
        ):
            out.append(F.normalize(encode(x.cuda()), dim=1).cpu())
        m = metrics(torch.cat(out), mars, qi, np.arange(len(mars)))
        assert m["valid_queries"] == 1980
        m["seconds"] = time.time() - start
        return m

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    head = nn.Linear(384, 563).cuda()
    params = list(model.parameters()) + list(head.parameters())

    def make_groups():
        groups = {}
        n = len(model.blocks)
        for key, p in model.named_parameters():
            if not p.requires_grad:
                continue
            depth = (
                int(key.split(".")[1]) + 1
                if key.startswith("blocks.")
                else (n + 1 if key.startswith("norm") else 0)
            )
            scale = cfg["decay"] ** (n + 1 - depth)
            wd = cfg["wd"] if p.ndim > 1 and not key.endswith(".bias") else 0.0
            group = groups.setdefault(
                (depth, wd),
                dict(
                    params=[],
                    lr=cfg["lr"] * scale,
                    peak=cfg["lr"] * scale,
                    floor=1e-6 * scale,
                    weight_decay=wd,
                ),
            )
            group["params"].append(p)
        for key, p in head.named_parameters():
            wd = cfg["wd"] if p.ndim > 1 else 0.0
            groups[("head", key)] = dict(
                params=[p],
                lr=cfg["head"],
                peak=cfg["head"],
                floor=1e-5,
                weight_decay=wd,
            )
        return list(groups.values())

    opt = torch.optim.AdamW(make_groups())
    scaler = torch.amp.GradScaler("cuda")
    history = []
    epochs = 150
    name = "BUSH150"
    output = args.exports
    output.mkdir(exist_ok=True)

    def save_pt(payload, name):
        tmp = localdir / "stage.pt"
        torch.save(payload, tmp)
        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None
        save_local(tmp, name)
        tmp.unlink()

    def sync_report():
        localreport.write_text(
            json.dumps(
                dict(recipe=recipe, history=history, best_epoch=best_epoch),
                indent=2,
                allow_nan=False,
            )
        )
        save_local(localreport, "report.json")

    def save_best():
        save_pt(
            dict(
                recipe=recipe,
                epoch=history[-1]["epoch"],
                model=model.state_dict(),
                head=head.state_dict(),
            ),
            "best.pt",
        )

    best_epoch = None
    items = inventory()
    if "resume.pt" in items:
        read_local("resume.pt", localstate)
        ck = torch.load(localstate, map_location="cpu", weights_only=True)
        assert ck["recipe"] == recipe
        history = ck["history"]
        assert [x["epoch"] for x in history] == list(range(101, 101 + len(history)))
        model.load_state_dict(ck["model"])
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        best_epoch = ck["best_epoch"]
        del ck
        localstate.unlink()
        if history and best_epoch == history[-1]["epoch"]:
            save_best()
        elif best_epoch is not None:
            assert "best.pt" in items
        sync_report()
    else:
        assert not items, "Existing output without recovery checkpoint"
        source = args.source
        ck = torch.load(source, map_location="cpu", weights_only=True)
        assert ck.get("epoch", ck.get("history", [{}])[-1].get("epoch")) == 100, (
            "Expected epoch 100 source"
        )
        old = ck["recipe"]
        assert (
            old["cache_hashes"] == hashes
            and old["commit"] == commit
            and old["resolution"] == [H, WID]
        )
        model.load_state_dict(ck["model"], strict=True)
        head.load_state_dict(ck["head"], strict=True)
        del ck
        print("Initialized from E100; fresh optimizer", flush=True)
    for e in range(101 + len(history), epochs + 1):
        check_space()
        random.seed(SEED + e)
        torch.manual_seed(SEED + e)
        torch.cuda.manual_seed_all(SEED + e)
        g = torch.Generator(device="cuda").manual_seed(SEED + e)
        model.train()
        head.train()
        for group in opt.param_groups:
            peak, floor = group["peak"], group["floor"]
            group["lr"] = (
                peak * (e - 100) / 3
                if e <= 103
                else floor
                + (peak - floor) * (1 + math.cos(math.pi * (e - 104) / 46)) / 2
            )
        sums = np.zeros(4)
        skipped = 0
        start = time.time()
        for step, (x, y, rows) in enumerate(
            DataLoader(
                TrainDS(rs, frames),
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
            t = tables[0][rows] @ tables[0][rows].T
            fr = encode(train_mask(x, g))
            zr = F.normalize(fr, dim=1)
            sr = zr @ zr.T
            task = 0.7 * (
                F.cross_entropy(head(f), y, label_smoothing=0.1) + trip(z, y)
            ) + 0.3 * (F.cross_entropy(head(fr), y, label_smoothing=0.1) + trip(zr, y))
            mc = margins(sim, y).detach()
            mr = margins(sr, y)
            mt = margins(t, y).detach()
            weight = (mt > 0).float() * (1 + (mc - mr.detach()).clamp(0, 2))
            target = torch.maximum(mc.clamp_min(0), mt).clamp_max(2)
            extra = (
                weight * F.relu(target - mr).square()
            ).sum() / weight.sum().clamp_min(1)
            kd = (F.mse_loss(sim, t) + extra) / 2
            loss = task + cfg["kd"] * kd
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            oldscale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += int(scaler.get_scale() < oldscale)
            sums += [loss.item(), task.item(), kd.item(), extra.item()]
            if step % 100 == 0:
                print(name, e, step, steps, flush=True)
        entry = dict(
            epoch=e,
            loss=(sums / steps).tolist(),
            amp_skips=skipped,
            seconds=time.time() - start,
            lr=[g["lr"] for g in opt.param_groups],
        )
        improved = False
        if e % 5 == 0:
            entry["validation"] = evaluate()
            improved = (
                best_epoch is None
                or entry["validation"]["clean"]["mAP"]
                > history[best_epoch - 101]["validation"]["clean"]["mAP"]
            )
            if improved:
                best_epoch = e
        if e % 25 == 0:
            entry["mars_test"] = test_mars()
        history.append(entry)
        save_pt(
            dict(
                recipe=recipe,
                history=history,
                best_epoch=best_epoch,
                model=model.state_dict(),
                head=head.state_dict(),
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
            ),
            "resume.pt",
        )
        if improved:
            save_best()
        if e in (125, 150):
            torch.save(
                dict(
                    recipe=recipe,
                    epoch=e,
                    model=model.state_dict(),
                    head=head.state_dict(),
                ),
                output / f"BUSH_E{e}.pt",
            )
        sync_report()
        print(entry, flush=True)
    print(
        "Completed",
        len(history),
        "additional epochs; best validation epoch",
        best_epoch,
        flush=True,
    )
    shutil.copyfile(localreport, output / "report.json")
    print("Local outputs:", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "exports", "inputs", "frames-root", "backbone", "output"):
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
    if args.exports.resolve() == args.output.resolve():
        parser.error("Use separate run and export directories")
    import fcntl

    args.output.mkdir(parents=True, exist_ok=True)
    args.frames_root.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / ".lock").open("a") as lock,
        tempfile.TemporaryDirectory() as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, Path(tmp))
