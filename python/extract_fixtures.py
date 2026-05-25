"""Extract numerical fixtures from the LongCat-Video Python modules so the
Rust port can be developed TDD-style: every layer first gets a failing
Rust test that loads inputs and expected outputs from disk, then the Rust
code is written until the test passes.

Each fixture is written as a single .safetensors file containing the
inputs ('in_*') and expected outputs ('out_*') for one call to one
function. Tiny integer scalars (shapes, dims) ride along as a small
int64 tensor named 'meta_*'.

Run from the project root:
    tmp/venv/bin/python python/extract_fixtures.py [layer_name]

By default extracts every available layer. The first layer is rope_3d.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

# Project root (caaaat-rs/) — fixtures live here so Rust tests find them
# at CARGO_MANIFEST_DIR/fixtures/.
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
FIXTURES = PROJECT_ROOT / "fixtures"

# The Python source we're porting lives in tmp/LongCat-Video/ (gitignored;
# cloned from upstream). Put it on sys.path so `from longcat_video.modules...`
# works without installing the upstream package.
LONGCAT_SRC = PROJECT_ROOT / "tmp" / "LongCat-Video"
if not LONGCAT_SRC.exists():
    sys.exit(
        f"upstream Python source not found at {LONGCAT_SRC}.\n"
        "Clone it with: git clone <upstream-url> tmp/LongCat-Video"
    )
sys.path.insert(0, str(LONGCAT_SRC))


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def _i64(*vals: int) -> torch.Tensor:
    return torch.tensor(list(vals), dtype=torch.int64)


def _save(name: str, tensors: dict[str, torch.Tensor]) -> Path:
    out_dir = FIXTURES / name.split("/")[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = FIXTURES / f"{name}.safetensors"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # safetensors refuses non-contiguous tensors; force contiguity.
    tensors = {k: v.detach().contiguous() for k, v in tensors.items()}
    save_file(tensors, str(out_path))
    print(f"  wrote {out_path.relative_to(PROJECT_ROOT)}  ({len(tensors)} tensors)")
    return out_path


# ---------------------------------------------------------------------------
# rope_3d
# ---------------------------------------------------------------------------


def extract_rope_3d() -> None:
    from longcat_video.modules.rope_3d import RotaryPositionalEmbedding, rotate_half

    print("[rope_3d]")

    # rotate_half — simple, deterministic, exercises a tiny tensor.
    _set_seed(0)
    x = torch.randn(2, 3, 4, 8, dtype=torch.float32)
    _save(
        "rope_3d/rotate_half_small",
        {"in_x": x, "out_y": rotate_half(x).float()},
    )

    # precompute_freqs_cis_3d — the table the forward pass relies on.
    # cp_split_hw=(1,1) makes the context-parallel branch a no-op.
    cases_freqs = [
        # (head_dim, T, H, W)
        (64, 2, 4, 4),
        (96, 3, 6, 5),
        (128, 4, 8, 8),
        (128, 1, 16, 16),
    ]
    for head_dim, t, h, w in cases_freqs:
        rope = RotaryPositionalEmbedding(head_dim=head_dim, cp_split_hw=(1, 1))
        freqs = rope.precompute_freqs_cis_3d((t, h, w))
        _save(
            f"rope_3d/freqs_d{head_dim}_t{t}_h{h}_w{w}",
            {
                "out_freqs": freqs.float(),
                "meta_grid": _i64(t, h, w),
                "meta_head_dim": _i64(head_dim),
            },
        )

    # forward — the full rotated q,k pair.
    cases_forward = [
        # (B, n_head, head_dim, T, H, W)
        (1, 2, 64, 2, 4, 4),
        (2, 4, 96, 3, 6, 5),
        (1, 8, 128, 2, 8, 8),
    ]
    for b, n_head, head_dim, t, h, w in cases_forward:
        _set_seed(b * 1000 + n_head * 100 + head_dim + t + h + w)
        seq = t * h * w
        q = torch.randn(b, n_head, seq, head_dim, dtype=torch.float32)
        k = torch.randn(b, n_head, seq, head_dim, dtype=torch.float32)
        rope = RotaryPositionalEmbedding(head_dim=head_dim, cp_split_hw=(1, 1))
        q_out, k_out = rope(q, k, (t, h, w))
        _save(
            f"rope_3d/forward_b{b}_h{n_head}_d{head_dim}_t{t}_y{h}_x{w}",
            {
                "in_q": q,
                "in_k": k,
                "out_q": q_out.float(),
                "out_k": k_out.float(),
                "meta_grid": _i64(t, h, w),
                "meta_head_dim": _i64(head_dim),
            },
        )


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# scheduler (FlowMatchEulerDiscreteScheduler)
# ---------------------------------------------------------------------------


def extract_scheduler() -> None:
    from longcat_video.modules.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    print("[scheduler]")

    # LongCat's scheduler config: shift=7.0, use_dynamic_shifting=False,
    # invert_sigmas=False, time_shift_type=linear. All sigma-conversion paths
    # off. Match that exactly.
    def make_scheduler():
        return FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=7.0,
            use_dynamic_shifting=False,
            invert_sigmas=False,
            time_shift_type="linear",
        )

    # set_timesteps — record the schedule it produces at several step counts.
    for n_steps in [4, 16, 50]:
        sch = make_scheduler()
        sch.set_timesteps(n_steps)
        _save(
            f"scheduler/set_timesteps_n{n_steps}",
            {
                "out_timesteps": sch.timesteps.float(),
                "out_sigmas": sch.sigmas.float(),
                "meta_n_steps": _i64(n_steps),
            },
        )

    # set_timesteps with a custom sigma list (matches the pipeline's
    # `sigmas=sigmas, device=device` calling pattern).
    custom_sigmas = [1.0, 0.75, 0.5, 0.25, 0.1, 0.0]
    n_custom = len(custom_sigmas) - 1  # the last one (0.0) gets appended; n_steps excludes it
    sch = make_scheduler()
    # diffusers' set_timesteps interprets the passed sigmas as one-per-step
    # (no terminal); pass the first n_custom entries.
    sch.set_timesteps(n_custom, sigmas=custom_sigmas[:n_custom])
    _save(
        "scheduler/set_timesteps_custom",
        {
            "in_sigmas": torch.tensor(custom_sigmas[:n_custom], dtype=torch.float32),
            "out_timesteps": sch.timesteps.float(),
            "out_sigmas": sch.sigmas.float(),
            "meta_n_steps": _i64(n_custom),
        },
    )

    # step — run a full denoising loop on a tiny random sample with random
    # "model outputs" each step; record every (sample_in, model_out, t, sample_out).
    _set_seed(42)
    n_steps = 8
    sch = make_scheduler()
    sch.set_timesteps(n_steps)
    sample = torch.randn(2, 4, 8, 8, dtype=torch.float32)  # (B, C, H, W) shape doesn't matter
    samples_in: list[torch.Tensor] = []
    model_outs: list[torch.Tensor] = []
    timesteps_used: list[torch.Tensor] = []
    samples_out: list[torch.Tensor] = []
    for t in sch.timesteps:
        model_out = torch.randn_like(sample)
        samples_in.append(sample.clone())
        model_outs.append(model_out.clone())
        timesteps_used.append(t.clone())
        sample = sch.step(model_out, t, sample, return_dict=False)[0]
        samples_out.append(sample.clone())
    # Stack across the step dim as the leading dim so we can index easily in Rust.
    _save(
        f"scheduler/step_loop_n{n_steps}",
        {
            "in_samples": torch.stack(samples_in, dim=0),
            "in_model_outs": torch.stack(model_outs, dim=0),
            "in_timesteps": torch.stack(timesteps_used, dim=0).float(),
            "out_samples": torch.stack(samples_out, dim=0),
            "out_sigmas": sch.sigmas.float(),
            "out_timesteps": sch.timesteps.float(),
            "meta_n_steps": _i64(n_steps),
        },
    )


LAYERS = {
    "rope_3d": extract_rope_3d,
    "scheduler": extract_scheduler,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "layer",
        nargs="?",
        default="all",
        help=f"Which layer to extract. One of: {', '.join(LAYERS)}, or 'all'.",
    )
    args = parser.parse_args()

    FIXTURES.mkdir(parents=True, exist_ok=True)

    selected = LAYERS.keys() if args.layer == "all" else [args.layer]
    for name in selected:
        if name not in LAYERS:
            sys.exit(f"unknown layer: {name!r} (known: {sorted(LAYERS)})")
        LAYERS[name]()

    print(f"\nFixtures in {FIXTURES.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
