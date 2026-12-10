"""Duke E150 continuation. Adapted from the original training program for local filesystem I/O."""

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

    import random, re, subprocess, zipfile, time
    from PIL import Image
    from torchvision import transforms
    from torch.utils.data import Dataset, DataLoader, Sampler
    import torch.nn.functional as F

    base = args.duke_root
    assert torch.cuda.is_available(), "CUDA is required"

    def sha(p):
        with open(p, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    def load(p):
        return torch.load(p, map_location="cpu", weights_only=True)

    EXT = {".jpg", ".jpeg", ".png", ".bmp"}

    def locate(name):
        matches = [p for p in base.rglob(name) if p.is_dir()]
        if base.name == name:
            matches.insert(0, base)
        assert len(matches) == 1, (name, matches)
        return matches[0]

    def scan(name):
        out = []
        for p in sorted(locate(name).iterdir()):
            if not p.is_dir() or not p.name.isdigit():
                continue
            for tr in sorted(p.iterdir()):
                if not tr.is_dir():
                    continue
                seq = sorted(
                    x for x in tr.rglob("*") if x.is_file() and x.suffix.lower() in EXT
                )
                if not seq:
                    continue
                cams = {int(re.search(r"[cC](\d+)", x.name).group(1)) for x in seq}
                assert len(cams) == 1
                out.append((seq, int(p.name), cams.pop()))
        return out

    alltrain = scan("train")
    query = scan("query")
    gallery = scan("gallery")
    assert len(query) == 702 and len(gallery) == 2636, (len(query), len(gallery))
    assert len(set(r[1] for r in alltrain)) == 702
    assert not {r[1] for r in alltrain} & {r[1] for r in query + gallery}
    # Identity-disjoint validation, restricted to identities with cross-camera positives.
    SEED = 468
    eligible = sorted(
        p
        for p in {r[1] for r in alltrain}
        if len({r[2] for r in alltrain if r[1] == p}) >= 2
    )
    rng = random.Random(SEED)
    valp = set(rng.sample(eligible, 70))
    rs = [r for r in alltrain if r[1] not in valp]
    vq = []
    vg = []
    for p in sorted(valp):
        group = [r for r in alltrain if r[1] == p]
        vq.append(group[0])
        vg.extend(group[1:])
    vr = vq + vg
    nq = len(vq)
    pid = np.array([r[1] for r in rs])
    cam = np.array([r[2] for r in rs])
    classes = len(set(pid))
    assert classes == 632
    H, WID, frames, chunk, steps = 256, 128, 8, 16, len(rs) // 16
    source_cfg = dict(
        lr=5e-5,
        head=3e-4,
        decay=1.0,
        wd=0.05,
        kd=2.0,
        margin=0.3,
        P=8,
        K=2,
        cross=False,
        temporal=False,
        crop=False,
        mask=0.25,
    )
    cfg = dict(source_cfg, lr=2e-5, head=1e-4, cross=True, temporal=True, crop=True)

    def sample(seq, n):
        return [seq[i] for i in np.linspace(0, len(seq) - 1, n).round().astype(int)]

    # Hash selected image contents, not absolute paths, to detect changed data on recovery.
    h = hashlib.sha256()
    for tag, records, n in [
        ("train", rs, 8),
        ("train_student", rs, 4),
        ("val", vr, 4),
        ("query", query, 4),
        ("gallery", gallery, 4),
    ]:
        for seq, p, c in records:
            h.update(json.dumps([tag, p, c, len(seq)]).encode())
            for f in sample(seq, n):
                h.update(f.name.encode())
                h.update(bytes.fromhex(sha(f)))
    data_hash = h.hexdigest()
    assert (
        data_hash == "d65b748abdbf6a604870f810a07d83050b305cbf0fc7a2371ccc5bcbcbf05048"
    )
    print(
        "Dataset verified:",
        len(rs),
        "training tracklets;",
        classes,
        "identities;",
        steps,
        "steps/epoch",
    )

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

    EPOCHS = 100
    STEPS = 471
    SEED = 468
    labels = np.searchsorted(np.unique(pid), pid)

    class TrainDS(DS):
        def __getitem__(self, i):
            if cfg["temporal"]:
                paths = self.rs[i][0]
                out = []
                for j in range(self.n):
                    lo = j * len(paths) // self.n
                    hi = max(lo + 1, (j + 1) * len(paths) // self.n)
                    with Image.open(paths[random.randrange(lo, hi)]) as im:
                        out.append(make_tf()(im.convert("RGB")))
                x = torch.stack(out)
            else:
                x = super().__getitem__(i)
            if cfg["crop"]:
                a, b = random.randrange(21), random.randrange(21)
                x = F.pad(x, (10, 10, 10, 10), mode="replicate")[
                    :, :, a : a + H, b : b + WID
                ]
            if random.random() < 0.5:
                x = x.flip(-1)
            return x, int(labels[i]), i

    class PK(Sampler):
        def __init__(self, e):
            self.e = e

        def __len__(self):
            return steps

        def __iter__(self):
            rng = random.Random(SEED + self.e * 100003)
            groups = {i: np.flatnonzero(labels == i).tolist() for i in range(classes)}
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
                    (
                        torch.utils.checkpoint.checkpoint(
                            lambda v: model.forward_features(v)["x_norm_clstoken"],
                            c,
                            use_reentrant=False,
                        )
                        if model.training and torch.is_grad_enabled()
                        else model.forward_features(c)["x_norm_clstoken"]
                    )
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

    # Cache is persisted separately from optimizer state, within the same 500 MiB budget.
    tc = load(args.teacher_cache)
    assert (
        tc["data_hash"] == data_hash
        and tc["teacher_sha"]
        == "8693f754135469cbe7a29725c8e0d10c99faaac3a5446b7feb7f384407772f8e"
    )
    assert tc["teacher_commit"] == "fd467fa104981a0539262171472d12f605a018d1"
    assert tc["table"].shape == (len(rs), 1024) and torch.isfinite(tc["table"]).all()
    tables = [tc["table"].cuda()]
    cachehash = hashlib.sha256(tc["table"].numpy().tobytes()).hexdigest()
    SHA = "08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d"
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
    model.load_state_dict(load(p), strict=True)
    model.cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    recipe = dict(
        version=1,
        dataset="DukeMTMC-VideoReID",
        config=cfg,
        seed=SEED,
        epochs=100,
        warmup=5,
        resolution=[H, WID],
        frames=frames,
        steps=steps,
        data_hash=data_hash,
        val_pids=sorted(valp),
        cache_hash=cachehash,
        teacher_sha=tc["teacher_sha"],
        teacher_commit=tc["teacher_commit"],
        pretrained_sha=SHA,
        commit=commit,
        clean_weight=0.7,
        label_smoothing=0.1,
        validation_every=10,
        test_every=25,
        test_protocol="official query/gallery clean cosine",
        rng_policy="epoch reseeding of Python NumPy Torch CUDA sampler workers and mask generator",
    )
    assert (
        cachehash == "d08a60819703a698a1dfe38d2292dd83ab09e26ffcdc238c2036ba12319100be"
    )
    recipe.update(
        epochs=30,
        source_epoch=120,
        source_sha256=sha(args.source),
        warmup=3,
        validation_every=5,
        test_every=30,
    )
    del tc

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

    @torch.inference_mode()
    def test_duke():
        model.eval()
        out = []
        start = time.time()
        for x in DataLoader(
            DS(query + gallery, frames), batch_size=16, num_workers=2, pin_memory=True
        ):
            out.append(F.normalize(encode(x.cuda()), dim=1).cpu())
        m = metrics(
            torch.cat(out),
            query + gallery,
            np.arange(len(query)),
            np.arange(len(query), len(query) + len(gallery)),
        )
        assert m["valid_queries"] == 702
        m["seconds"] = time.time() - start
        return m

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    head = nn.Linear(384, classes).cuda()
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(
        [
            dict(
                params=list(model.parameters()),
                lr=cfg["lr"],
                peak=cfg["lr"],
                floor=1e-6,
            ),
            dict(
                params=list(head.parameters()),
                lr=cfg["head"],
                peak=cfg["head"],
                floor=1e-5,
            ),
        ],
        weight_decay=cfg["wd"],
    )
    scaler = torch.amp.GradScaler("cuda")
    history = []
    epochs = 30
    name = "BUSH8_GENERALIZATION"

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
                epoch=len(history),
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
        assert ck["epoch"] == len(history)
        assert [x["epoch"] for x in history] == list(range(1, len(history) + 1))
        model.load_state_dict(ck["model"])
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        best_epoch = ck["best_epoch"]
        del ck
        localstate.unlink()
        if best_epoch == len(history):
            save_best()
        elif best_epoch is not None:
            assert "best.pt" in items
            bp = localdir / "verify_best.pt"
            read_local("best.pt", bp)
            bc = load(bp)
            assert bc["epoch"] == best_epoch and bc["recipe"] == recipe
            del bc
            bp.unlink()
        sync_report()
    else:
        assert not items, "Existing output without recovery checkpoint"
        ck = load(args.source)
        assert (
            ck["epoch"] == 20
            and ck["recipe"]["source_epoch"] == 100
            and ck["recipe"]["frames"] == 8
            and ck["recipe"]["data_hash"] == data_hash
            and ck["recipe"]["cache_hash"] == cachehash
            and ck["recipe"]["config"] == source_cfg
        )
        assert ck["history"][-1]["absolute_epoch"] == 120
        model.load_state_dict(ck["model"], strict=True)
        head.load_state_dict(ck["head"], strict=True)
        del ck
        print("Initialized from verified E120; fresh optimizer for 30-epoch schedule")
    for e in range(len(history) + 1, epochs + 1):
        check_space()
        random.seed(SEED + 120 + e)
        np.random.seed(SEED + 120 + e)
        torch.manual_seed(SEED + 120 + e)
        torch.cuda.manual_seed_all(SEED + 120 + e)
        g = torch.Generator(device="cuda").manual_seed(SEED + 120 + e)
        model.train()
        head.train()
        for group in opt.param_groups:
            peak, floor = group["peak"], group["floor"]
            group["lr"] = (
                peak * e / 3
                if e <= 3
                else floor + (peak - floor) * (1 + math.cos(math.pi * (e - 4) / 26)) / 2
            )
        sums = np.zeros(4)
        skipped = 0
        start = time.time()
        for step, (x, y, rows) in enumerate(
            DataLoader(
                TrainDS(rs, frames),
                batch_sampler=PK(120 + e),
                num_workers=2,
                pin_memory=True,
                generator=torch.Generator().manual_seed(SEED + 120 + e),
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
            fr = encode(mask(x, g, cfg["mask"]))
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
            absolute_epoch=120 + e,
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
                > history[best_epoch - 1]["validation"]["clean"]["mAP"]
            )
            if improved:
                best_epoch = e
        if e == 30:
            entry["duke_test"] = test_duke()
        history.append(entry)
        save_pt(
            dict(
                recipe=recipe,
                epoch=e,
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
        sync_report()
        print(entry, flush=True)
    print(
        "Completed",
        len(history),
        "additional epochs; best validation absolute epoch",
        120 + best_epoch,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source",
        "inputs",
        "duke-root",
        "teacher-cache",
        "backbone",
        "output",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != "linux" or sys.flags.optimize:
        parser.error(
            "Use Linux with normal Python assertions enabled for the historical training program"
        )
    import fcntl

    args.output.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / ".lock").open("a") as lock,
        tempfile.TemporaryDirectory() as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, Path(tmp))
