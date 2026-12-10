"""Measure forward operator FLOPs of the pinned student and PSTA on one tracklet."""

import argparse
import json
import sys
from pathlib import Path
import torch
from torch.utils.flop_counter import FlopCounterMode


def run(args):
    sys.path[:0] = [str(args.dinov3), str(args.psta)]
    from dinov3.hub.backbones import dinov3_vits16
    from models.PSTA import PSTA
    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch.set_num_threads(2)
    student = dinov3_vits16(pretrained=False).eval()
    student.load_state_dict(
        torch.load(args.student_weights, map_location="cpu", weights_only=True),
        strict=True,
    )
    state = torch.load(args.teacher_weights, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    teacher = PSTA(
        num_classes=state["classifier.0.weight"].shape[0],
        model_name="resnet50",
        pretrain_choice="none",
        seq_len=8,
    ).eval()
    teacher.load_state_dict(state, strict=True)
    rows = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for name, model, frames in [
            ("BUSH", student, 4),
            ("BUSH", student, 8),
            ("PSTA", teacher, 8),
        ]:
            clips = torch.zeros(1, frames, 3, 256, 128)
            ids = torch.zeros(1, dtype=torch.long)
            with FlopCounterMode(display=False) as counter:
                if name == "BUSH":
                    z = model.forward_features(clips.flatten(0, 1))[
                        "x_norm_clstoken"
                    ].mean(0, keepdim=True)
                else:
                    z = model(clips, ids, ids)[0]
            assert torch.isfinite(z).all() and z.norm() > 0
            rows.append(
                dict(
                    model=name,
                    frames=frames,
                    embedding=z.shape[-1],
                    parameters=sum(p.numel() for p in model.parameters()),
                    forward_gflops=counter.get_total_flops() / 1e9,
                )
            )
    return dict(
        torch=torch.__version__,
        resolution=[256, 128],
        batch_size=1,
        counter="PyTorch FlopCounterMode, CPU FP32, math SDPA; multiply-add counts as two FLOPs",
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("dinov3", "psta", "student-weights", "teacher-weights", "output"):
        p.add_argument("--" + n, required=True, type=Path)
    args = p.parse_args()
    result = run(args)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["rows"]))
