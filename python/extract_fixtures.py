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


def _stub_heavy_avatar_imports() -> None:
    """avatar/attention.py imports a handful of things at module scope that
    aren't actually used in the path we're testing — block-sparse attention
    (triton-backed; doesn't build on aarch64) and the audio_process package
    (librosa/transformers/torchaudio). Pre-register no-op stubs for both so
    the import chain succeeds; the multitalk paths that would call into them
    are explicit scope cuts in the Rust port and raise if anyone re-enables
    them under the stub."""
    import types

    import importlib.machinery

    def _make_stub(fq_name: str, **attrs):
        m = types.ModuleType(fq_name)
        m.__path__ = []  # treat as a package
        # diffusers.utils.import_utils does `importlib.util.find_spec("xformers")`
        # and barfs if __spec__ is None. Attach a synthetic spec so the
        # discovery probes succeed.
        m.__spec__ = importlib.machinery.ModuleSpec(fq_name, loader=None)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    def _raise(*_args, **_kwargs):
        raise NotImplementedError("stubbed for fixture extraction")

    bsa_pkg = _make_stub("longcat_video.block_sparse_attention")
    bsa_iface = _make_stub(
        "longcat_video.block_sparse_attention.bsa_interface",
        flash_attn_bsa_3d=_raise,
    )
    audio_pkg = _make_stub("longcat_video.audio_process")
    audio_tu = _make_stub(
        "longcat_video.audio_process.torch_utils",
        get_attn_map_with_target=_raise,
    )
    cp_pkg = _make_stub("longcat_video.context_parallel")
    cp_util = _make_stub(
        "longcat_video.context_parallel.context_parallel_util",
        gather_cp=lambda *a, **k: _raise(),
        split_cp_2d=lambda *a, **k: _raise(),
    )
    # ulysses_wrapper is a decorator — return the function unchanged so the
    # decorated _process_attn keeps its signature.
    cp_ul = _make_stub(
        "longcat_video.context_parallel.ulysses_wrapper",
        ulysses_wrapper=lambda f: f,
    )

    # xformers.memory_efficient_attention is unavailable on aarch64. Stub it
    # with torch SDPA so the dense softmax path matches the candle reference.
    xfm = _make_stub("xformers")
    xfm_ops = _make_stub("xformers.ops")

    def memory_efficient_attention(q, k, v, attn_bias=None, op=None, **_):
        # Inputs come in as (B, M, H, K). torch's SDPA expects (B, H, M, K).
        import torch.nn.functional as F
        q_ = q.transpose(1, 2)
        k_ = k.transpose(1, 2)
        v_ = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=attn_bias)
        return out.transpose(1, 2).contiguous()

    xfm_ops.memory_efficient_attention = memory_efficient_attention
    xfm.ops = xfm_ops

    for m in [bsa_pkg, bsa_iface, audio_pkg, audio_tu, cp_pkg, cp_util, cp_ul, xfm, xfm_ops]:
        sys.modules.setdefault(m.__name__, m)


_stub_heavy_avatar_imports()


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


# ---------------------------------------------------------------------------
# blocks (RMSNorm_FP32, FeedForwardSwiGLU, LayerNorm_FP32, modulate_fp32)
# ---------------------------------------------------------------------------


def _save_state_dict(prefix: str, module: torch.nn.Module, extra: dict) -> dict:
    """Pack a module's parameters under `weight.<name>` keys alongside extras."""
    out = dict(extra)
    for name, p in module.state_dict().items():
        out[f"weight.{name}"] = p.detach().float().contiguous()
    return out


def extract_blocks() -> None:
    from longcat_video.modules.blocks import (
        RMSNorm_FP32,
        FeedForwardSwiGLU,
        LayerNorm_FP32,
        modulate_fp32,
        TimestepEmbedder,
    )

    print("[blocks]")

    # RMSNorm_FP32 — weight is initialized to ones; override with a random
    # weight so the test exercises the weight multiplication, not just an
    # identity scale.
    for dim, batch_shape in [(64, (2, 4)), (128, (1, 8, 16))]:
        _set_seed(dim)
        norm = RMSNorm_FP32(dim=dim, eps=1e-6).eval()
        with torch.no_grad():
            norm.weight.copy_(torch.randn(dim))
        x = torch.randn(*batch_shape, dim, dtype=torch.float32)
        with torch.no_grad():
            y = norm(x)
        _save(
            f"blocks/rmsnorm_d{dim}_{'x'.join(str(s) for s in batch_shape)}",
            _save_state_dict(
                "norm",
                norm,
                {"in_x": x, "out_y": y.float(), "meta_dim": _i64(dim)},
            ),
        )

    # FeedForwardSwiGLU — three linears, no bias. Pick dims matching the
    # actual hidden-dim rounding so the Rust port reproduces the same shape.
    for dim, hidden in [(64, 128), (256, 768)]:
        _set_seed(dim ^ hidden)
        ffn = FeedForwardSwiGLU(dim=dim, hidden_dim=hidden).eval()
        with torch.no_grad():
            for p in ffn.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        x = torch.randn(2, 7, dim, dtype=torch.float32)
        with torch.no_grad():
            y = ffn(x)
        _save(
            f"blocks/swiglu_d{dim}_h{hidden}",
            _save_state_dict(
                "ffn",
                ffn,
                {
                    "in_x": x,
                    "out_y": y.float(),
                    "meta_dim": _i64(dim),
                    "meta_hidden_dim": _i64(ffn.hidden_dim),
                },
            ),
        )

    # LayerNorm_FP32 — with affine (weight + bias) and without.
    for dim, affine in [(64, True), (96, False)]:
        _set_seed(1000 + dim)
        ln = LayerNorm_FP32(dim=dim, eps=1e-6, elementwise_affine=affine).eval()
        if affine:
            with torch.no_grad():
                ln.weight.copy_(torch.randn(dim))
                ln.bias.copy_(torch.randn(dim))
        x = torch.randn(3, 5, dim, dtype=torch.float32)
        with torch.no_grad():
            y = ln(x)
        _save(
            f"blocks/layernorm_d{dim}_affine{int(affine)}",
            _save_state_dict(
                "ln",
                ln,
                {
                    "in_x": x,
                    "out_y": y.float(),
                    "meta_dim": _i64(dim),
                    "meta_affine": _i64(int(affine)),
                },
            ),
        )

    # modulate_fp32 — uses any norm function (we wrap LayerNorm here);
    # exercises the (norm(x) * (scale + 1) + shift) AdaLN modulation path.
    dim = 64
    _set_seed(7)
    ln = LayerNorm_FP32(dim=dim, eps=1e-6, elementwise_affine=False).eval()
    x = torch.randn(2, 3, dim, dtype=torch.float32)
    shift = torch.randn(2, 1, dim, dtype=torch.float32)
    scale = torch.randn(2, 1, dim, dtype=torch.float32)
    with torch.no_grad():
        y = modulate_fp32(ln, x, shift, scale)
    _save(
        f"blocks/modulate_d{dim}",
        {
            "in_x": x,
            "in_shift": shift,
            "in_scale": scale,
            "out_y": y.float(),
            "meta_dim": _i64(dim),
        },
    )

    # PatchEmbed3D — Conv3d with kernel = stride = patch. The Rust port
    # implements this as patchify + Linear; weight reshape is `(embed,
    # C_in*pT*pH*pW)`. Provide a few patch sizes and channel counts.
    from longcat_video.modules.blocks import PatchEmbed3D
    for in_chans, embed_dim, patch in [(3, 64, (1, 2, 2)), (4, 96, (1, 2, 2)), (8, 128, (2, 2, 2))]:
        _set_seed(in_chans * 1000 + embed_dim * 10 + patch[0] + patch[1] + patch[2])
        pe = PatchEmbed3D(patch_size=patch, in_chans=in_chans, embed_dim=embed_dim).eval()
        with torch.no_grad():
            for p in pe.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
        # Choose dims divisible by patch.
        t_in = 4 if patch[0] == 1 else 4
        h_in, w_in = 8, 8
        x = torch.randn(2, in_chans, t_in, h_in, w_in, dtype=torch.float32)
        with torch.no_grad():
            y = pe(x)  # (B, N, embed_dim)
        _save(
            f"blocks/patch_embed3d_c{in_chans}_e{embed_dim}_p{patch[0]}{patch[1]}{patch[2]}",
            _save_state_dict(
                "pe",
                pe,
                {
                    "in_x": x,
                    "out_y": y.float(),
                    "meta_in_chans": _i64(in_chans),
                    "meta_embed_dim": _i64(embed_dim),
                    "meta_patch": _i64(*patch),
                    "meta_input_thw": _i64(t_in, h_in, w_in),
                },
            ),
        )

    # CaptionEmbedder — Linear → GELU(tanh) → Linear, on shape (B, 1, N, C_in).
    from longcat_video.modules.blocks import CaptionEmbedder
    for in_c, hidden in [(64, 128), (256, 256)]:
        _set_seed(in_c + hidden)
        ce = CaptionEmbedder(in_channels=in_c, hidden_size=hidden).eval()
        with torch.no_grad():
            for p in ce.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
        x = torch.randn(2, 1, 10, in_c, dtype=torch.float32)
        with torch.no_grad():
            y = ce(x)
        _save(
            f"blocks/caption_embedder_i{in_c}_h{hidden}",
            _save_state_dict(
                "ce",
                ce,
                {
                    "in_x": x,
                    "out_y": y.float(),
                    "meta_in_channels": _i64(in_c),
                    "meta_hidden_size": _i64(hidden),
                },
            ),
        )

    # FinalLayer_FP32 — AdaLN (no gate) + Linear to (T_p*H_p*W_p*C_out).
    from longcat_video.modules.blocks import FinalLayer_FP32
    cases_fl = [
        # (hidden_size, num_patch, out_channels, adaln_dim, B, T, H, W)
        (64, 4, 4, 32, 2, 2, 4, 4),
        (96, 4, 8, 48, 1, 3, 4, 4),
    ]
    for hidden_size, num_patch, out_ch, adaln_dim, b, t, h, w in cases_fl:
        _set_seed(hidden_size + num_patch * 10 + out_ch * 100)
        fl = FinalLayer_FP32(
            hidden_size=hidden_size,
            num_patch=num_patch,
            out_channels=out_ch,
            adaln_tembed_dim=adaln_dim,
        ).eval()
        with torch.no_grad():
            for p in fl.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
        seq = t * h * w
        x = torch.randn(b, seq, hidden_size, dtype=torch.float32)
        t_emb = torch.randn(b, t, adaln_dim, dtype=torch.float32)
        with torch.no_grad():
            y = fl(x, t_emb, (t, h, w))
        _save(
            f"blocks/final_layer_d{hidden_size}_p{num_patch}_o{out_ch}_a{adaln_dim}_b{b}_t{t}_y{h}_x{w}",
            _save_state_dict(
                "fl",
                fl,
                {
                    "in_x": x,
                    "in_t": t_emb,
                    "out_y": y.float(),
                    "meta_dims": _i64(hidden_size, num_patch, out_ch, adaln_dim),
                    "meta_shape": _i64(b, t, h, w),
                },
            ),
        )

    # TimestepEmbedder — pure compute (sinusoidal embed + 2-layer MLP).
    # Stress with a few different (t_embed_dim, freq_size) combos so the
    # `dim % 2` zero-pad branch is also exercised (use an odd freq_size).
    for t_embed_dim, freq_size in [(64, 256), (128, 64), (96, 65)]:
        _set_seed(t_embed_dim + freq_size)
        te = TimestepEmbedder(t_embed_dim=t_embed_dim, frequency_embedding_size=freq_size).eval()
        with torch.no_grad():
            for p in te.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        t = torch.tensor([0.0, 1.0, 250.0, 500.0, 999.0], dtype=torch.float32)
        with torch.no_grad():
            y = te(t, dtype=torch.float32)
        _save(
            f"blocks/timestep_embedder_d{t_embed_dim}_f{freq_size}",
            _save_state_dict(
                "te",
                te,
                {
                    "in_t": t,
                    "out_y": y.float(),
                    "meta_t_embed_dim": _i64(t_embed_dim),
                    "meta_freq_size": _i64(freq_size),
                },
            ),
        )


# ---------------------------------------------------------------------------
# attention (Attention self-attn, MultiHeadCrossAttention)
# ---------------------------------------------------------------------------


def _stub_bsa_imports() -> None:
    """`longcat_video.modules.attention` unconditionally imports the BSA
    Triton kernels at module load time, which requires a matching
    torch/triton pair we don't have on CPU. Inject a stub module so the
    import succeeds; we never reach `flash_attn_bsa_3d` because the dense
    `_process_attn` monkey-patch replaces the entry point."""
    import types
    import sys

    if "longcat_video.block_sparse_attention.bsa_interface" in sys.modules:
        return

    pkg = types.ModuleType("longcat_video.block_sparse_attention")
    pkg.__path__ = []  # mark as a package
    sub = types.ModuleType("longcat_video.block_sparse_attention.bsa_interface")

    def _raise(*_a, **_kw):
        raise RuntimeError("flash_attn_bsa_3d stub called — BSA path not available on CPU")

    sub.flash_attn_bsa_3d = _raise
    sys.modules["longcat_video.block_sparse_attention"] = pkg
    sys.modules["longcat_video.block_sparse_attention.bsa_interface"] = sub


def _patch_attention_for_dense() -> None:
    """The Python `_process_attn` raises unless flashattn/xformers/bsa is
    enabled. Monkey-patch it to do plain dense scaled-dot-product attention
    so fixtures are reproducible without the GPU-only kernels."""
    _stub_bsa_imports()
    import torch.nn.functional as F
    from longcat_video.modules.attention import Attention, MultiHeadCrossAttention

    def dense_self(self, q, k, v, shape):
        # q,k,v: (B, H, S, D)
        return F.scaled_dot_product_attention(q, k, v, scale=self.scale)

    Attention._process_attn = dense_self

    def dense_cross(self, x, cond, kv_seqlen):
        import torch
        B, N, C = x.shape
        q = self.q_linear(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_linear(cond).view(B, -1, 2, self.num_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        scale = 1.0 / (self.head_dim ** 0.5)
        out = F.scaled_dot_product_attention(q, k, v, scale=scale)
        out = out.transpose(1, 2).contiguous().view(B, N, C)
        return self.proj(out)

    MultiHeadCrossAttention._process_cross_attn = dense_cross


def extract_attention() -> None:
    _patch_attention_for_dense()
    from longcat_video.modules.attention import Attention, MultiHeadCrossAttention

    print("[attention]")

    # Self-attention with 3D RoPE.
    cases_self = [
        # (dim, num_heads, T, H, W)
        (64, 4, 2, 4, 4),
        (96, 6, 3, 4, 4),
    ]
    for dim, n_heads, t, h, w in cases_self:
        head_dim = dim // n_heads
        if head_dim % 8 != 0:
            raise AssertionError(
                f"head_dim={head_dim} must be multiple of 8 for 3D RoPE (case dim={dim}, heads={n_heads})"
            )
        _set_seed(dim * 100 + n_heads * 10 + t + h + w)
        attn = Attention(dim=dim, num_heads=n_heads, cp_split_hw=(1, 1)).eval()
        with torch.no_grad():
            for p in attn.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
        b = 2
        seq = t * h * w
        x = torch.randn(b, seq, dim, dtype=torch.float32)
        with torch.no_grad():
            y = attn(x, shape=(t, h, w))
        _save(
            f"attention/self_d{dim}_h{n_heads}_t{t}_y{h}_x{w}",
            _save_state_dict(
                "attn",
                attn,
                {
                    "in_x": x,
                    "out_y": y.float(),
                    "meta_dim": _i64(dim),
                    "meta_num_heads": _i64(n_heads),
                    "meta_grid": _i64(t, h, w),
                },
            ),
        )

    # Cross-attention (no num_cond_latents branch — that's image conditioning).
    cases_cross = [
        # (dim, num_heads, B, N, M)  — N = query tokens, M = key/value tokens
        (64, 4, 2, 16, 32),
        (96, 6, 1, 24, 12),
    ]
    for dim, n_heads, b, n, m in cases_cross:
        _set_seed(dim * 1000 + n_heads * 100 + b * 10 + n + m)
        cattn = MultiHeadCrossAttention(dim=dim, num_heads=n_heads).eval()
        with torch.no_grad():
            for p in cattn.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
        x = torch.randn(b, n, dim, dtype=torch.float32)
        cond = torch.randn(b, m, dim, dtype=torch.float32)
        with torch.no_grad():
            y = cattn(x, cond, kv_seqlen=[m] * b)
        _save(
            f"attention/cross_d{dim}_h{n_heads}_b{b}_n{n}_m{m}",
            _save_state_dict(
                "cattn",
                cattn,
                {
                    "in_x": x,
                    "in_cond": cond,
                    "out_y": y.float(),
                    "meta_dim": _i64(dim),
                    "meta_num_heads": _i64(n_heads),
                    "meta_b": _i64(b),
                    "meta_n": _i64(n),
                    "meta_m": _i64(m),
                },
            ),
        )


# ---------------------------------------------------------------------------
# LongCatSingleStreamBlock (DiT block: AdaLN self-attn + cross-attn + FFN)
# ---------------------------------------------------------------------------


def extract_dit_block() -> None:
    _patch_attention_for_dense()
    from longcat_video.modules.longcat_video_dit import LongCatSingleStreamBlock

    print("[dit_block]")

    # Small but realistic shapes. mlp_ratio is an int in the Python code
    # (multiplied into hidden_size).
    cases = [
        # (hidden_size, num_heads, mlp_ratio, adaln_dim, B, T, H, W, M)
        (64, 4, 4, 32, 1, 2, 4, 4, 8),
        (96, 6, 4, 48, 2, 2, 4, 4, 12),
    ]
    for hidden_size, n_heads, mlp_ratio, adaln_dim, b, t, h, w, m in cases:
        _set_seed(hidden_size + n_heads + b + t + h + w + m)
        block = LongCatSingleStreamBlock(
            hidden_size=hidden_size,
            num_heads=n_heads,
            mlp_ratio=mlp_ratio,
            adaln_tembed_dim=adaln_dim,
            cp_split_hw=(1, 1),
        ).eval()
        with torch.no_grad():
            for p in block.parameters():
                p.copy_(torch.randn_like(p) * 0.05)

        seq = t * h * w
        x = torch.randn(b, seq, hidden_size, dtype=torch.float32)
        # Cross-attention sees flat conditioning: cond is (1, B*M, C); y_seqlens=[M]*B.
        y = torch.randn(1, b * m, hidden_size, dtype=torch.float32)
        # adaLN takes t embedding shaped (B, T, adaln_dim).
        t_emb = torch.randn(b, t, adaln_dim, dtype=torch.float32)

        with torch.no_grad():
            out = block(x, y, t_emb, [m] * b, (t, h, w))

        _save(
            f"dit_block/d{hidden_size}_h{n_heads}_m{mlp_ratio}_a{adaln_dim}_b{b}_t{t}_y{h}_x{w}_M{m}",
            _save_state_dict(
                "block",
                block,
                {
                    "in_x": x,
                    "in_y": y,
                    "in_t": t_emb,
                    "out": out.float(),
                    "meta_dims": _i64(hidden_size, n_heads, mlp_ratio, adaln_dim),
                    "meta_shape": _i64(b, t, h, w, m),
                },
            ),
        )


# ---------------------------------------------------------------------------
# LongCatVideoTransformer3DModel (full DiT, tiny config)
# ---------------------------------------------------------------------------


def extract_dit() -> None:
    _patch_attention_for_dense()
    # The DiT pulls in lora_utils and diffusers ModelMixin/ConfigMixin. We
    # construct the inner module directly so its `__init__` runs without
    # needing pretrained weights or HF config registration.
    from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel

    print("[dit]")

    # Tiny config — keeps fixture file size reasonable while still
    # exercising every code path (patchify, embedders, 2 blocks, final
    # layer, unpatchify).
    cfg = dict(
        in_channels=4,
        out_channels=4,
        hidden_size=64,
        depth=2,
        num_heads=4,
        caption_channels=32,
        mlp_ratio=4,
        adaln_tembed_dim=32,
        frequency_embedding_size=64,
        patch_size=(1, 2, 2),
        cp_split_hw=(1, 1),  # disable context parallel
        text_tokens_zero_pad=False,
    )

    _set_seed(1234)
    model = LongCatVideoTransformer3DModel(**cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.02)

    # Inputs.
    b, t_in, h_in, w_in = 1, 2, 8, 8
    hidden = torch.randn(b, cfg["in_channels"], t_in, h_in, w_in, dtype=torch.float32)
    timestep = torch.tensor([500.0], dtype=torch.float32)
    # (B, 1, M, caption_channels)
    m_tokens = 6
    enc = torch.randn(b, 1, m_tokens, cfg["caption_channels"], dtype=torch.float32)

    with torch.no_grad():
        out = model(hidden, timestep, enc)
    # out is (B, C_out, T, H, W) cast to f32 inside the model.

    tensors = _save_state_dict("model", model, {
        "in_hidden": hidden,
        "in_timestep": timestep,
        "in_encoder": enc,
        "out": out.float(),
        "meta_cfg": _i64(
            cfg["in_channels"], cfg["out_channels"],
            cfg["hidden_size"], cfg["depth"],
            cfg["num_heads"], cfg["caption_channels"],
            cfg["mlp_ratio"], cfg["adaln_tembed_dim"],
            cfg["frequency_embedding_size"],
            cfg["patch_size"][0], cfg["patch_size"][1], cfg["patch_size"][2],
        ),
        "meta_input": _i64(b, t_in, h_in, w_in, m_tokens),
    })
    _save("dit/tiny", tensors)


# ---------------------------------------------------------------------------
# pipeline: end-to-end denoising loop trajectory
# ---------------------------------------------------------------------------


def extract_pipeline_loop() -> None:
    _patch_attention_for_dense()
    from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel
    from longcat_video.modules.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    print("[pipeline_loop]")

    # Tiny model + a 4-step denoising trajectory.
    cfg = dict(
        in_channels=4,
        out_channels=4,
        hidden_size=64,
        depth=2,
        num_heads=4,
        caption_channels=32,
        mlp_ratio=4,
        adaln_tembed_dim=32,
        frequency_embedding_size=64,
        patch_size=(1, 2, 2),
        cp_split_hw=(1, 1),
        text_tokens_zero_pad=False,
    )
    _set_seed(7777)
    model = LongCatVideoTransformer3DModel(**cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.02)

    sch = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=7.0,
        use_dynamic_shifting=False,
        invert_sigmas=False,
        time_shift_type="linear",
    )
    n_steps = 4
    sch.set_timesteps(n_steps)

    # Initial state: random noise + a fixed text embedding.
    b, t_in, h_in, w_in, m = 1, 2, 8, 8, 6
    latents = torch.randn(b, cfg["in_channels"], t_in, h_in, w_in, dtype=torch.float32)
    enc = torch.randn(b, 1, m, cfg["caption_channels"], dtype=torch.float32)

    # Run the loop, capture latents at each step boundary.
    trajectory = [latents.clone()]
    timesteps_used = []
    with torch.no_grad():
        for t in sch.timesteps:
            t_batch = t.unsqueeze(0).expand(b).contiguous()
            timesteps_used.append(t.clone())
            noise_pred = model(latents, t_batch, enc)
            latents = sch.step(noise_pred, t, latents, return_dict=False)[0]
            trajectory.append(latents.clone())

    # Stack trajectory along a new leading dim (n_steps+1, B, C, T, H, W).
    traj = torch.stack(trajectory, dim=0)
    ts = torch.stack(timesteps_used, dim=0).float()

    tensors = _save_state_dict("model", model, {
        "in_initial_latents": trajectory[0].clone(),
        "in_encoder": enc,
        "in_timesteps": ts,
        "out_trajectory": traj.float(),
        "meta_cfg": _i64(
            cfg["in_channels"], cfg["out_channels"],
            cfg["hidden_size"], cfg["depth"],
            cfg["num_heads"], cfg["caption_channels"],
            cfg["mlp_ratio"], cfg["adaln_tembed_dim"],
            cfg["frequency_embedding_size"],
            cfg["patch_size"][0], cfg["patch_size"][1], cfg["patch_size"][2],
        ),
        "meta_shape": _i64(b, t_in, h_in, w_in, m),
        "meta_n_steps": _i64(n_steps),
    })
    _save("pipeline/loop_tiny", tensors)


def extract_pipeline_cfg() -> None:
    """CFG trajectory: same DiT, same scheduler, but run twice per step
    with two encoder embeddings; mix via guidance_scale."""
    _patch_attention_for_dense()
    from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel
    from longcat_video.modules.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    print("[pipeline_cfg]")

    cfg = dict(
        in_channels=4, out_channels=4, hidden_size=64, depth=2,
        num_heads=4, caption_channels=32, mlp_ratio=4, adaln_tembed_dim=32,
        frequency_embedding_size=64, patch_size=(1, 2, 2),
        cp_split_hw=(1, 1), text_tokens_zero_pad=False,
    )
    _set_seed(9999)
    model = LongCatVideoTransformer3DModel(**cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.02)

    sch = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=7.0, use_dynamic_shifting=False,
        invert_sigmas=False, time_shift_type="linear",
    )
    n_steps = 3
    sch.set_timesteps(n_steps)

    b, t_in, h_in, w_in, m = 1, 2, 8, 8, 6
    latents = torch.randn(b, cfg["in_channels"], t_in, h_in, w_in, dtype=torch.float32)
    enc_cond = torch.randn(b, 1, m, cfg["caption_channels"], dtype=torch.float32)
    enc_uncond = torch.zeros_like(enc_cond)  # "empty prompt" stand-in
    guidance_scale = 5.0

    trajectory = [latents.clone()]
    with torch.no_grad():
        for t in sch.timesteps:
            t_batch = t.unsqueeze(0).expand(b).contiguous()
            pred_cond = model(latents, t_batch, enc_cond)
            pred_uncond = model(latents, t_batch, enc_uncond)
            noise_pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            latents = sch.step(noise_pred, t, latents, return_dict=False)[0]
            trajectory.append(latents.clone())

    traj = torch.stack(trajectory, dim=0)
    tensors = _save_state_dict("model", model, {
        "in_initial_latents": trajectory[0].clone(),
        "in_encoder_cond": enc_cond,
        "in_encoder_uncond": enc_uncond,
        "out_trajectory": traj.float(),
        "meta_cfg": _i64(
            cfg["in_channels"], cfg["out_channels"],
            cfg["hidden_size"], cfg["depth"],
            cfg["num_heads"], cfg["caption_channels"],
            cfg["mlp_ratio"], cfg["adaln_tembed_dim"],
            cfg["frequency_embedding_size"],
            cfg["patch_size"][0], cfg["patch_size"][1], cfg["patch_size"][2],
        ),
        "meta_n_steps": _i64(n_steps),
        "meta_guidance_scale_x100": _i64(int(guidance_scale * 100)),
    })
    _save("pipeline/cfg_tiny", tensors)


# ---------------------------------------------------------------------------
# Conv3d — generic kernel/stride/padding (not just patchify)
# ---------------------------------------------------------------------------


def extract_conv3d() -> None:
    import torch.nn as nn

    print("[conv3d]")

    # (in_c, out_c, kernel, stride, padding, bias, B, T, H, W)
    cases = [
        (4, 8, (3, 3, 3), (1, 1, 1), (1, 1, 1), True, 2, 6, 8, 8),
        (8, 16, (3, 3, 3), (2, 2, 2), (1, 1, 1), True, 1, 4, 8, 8),
        (3, 4, (3, 1, 1), (1, 1, 1), (1, 0, 0), True, 1, 5, 6, 6),  # temporal-only causal-shaped
        (4, 4, (1, 3, 3), (1, 1, 1), (0, 1, 1), False, 2, 3, 5, 5),  # spatial-only, no bias
        (4, 8, (3, 3, 3), (1, 2, 2), (1, 1, 1), True, 1, 4, 6, 6),   # asymmetric stride
    ]
    for in_c, out_c, ks, st, pad, bias, b, t, h, w in cases:
        _set_seed(in_c * 1000 + out_c * 100 + ks[0] + ks[1] + ks[2] + b + t + h + w)
        conv = nn.Conv3d(in_c, out_c, kernel_size=ks, stride=st, padding=pad, bias=bias).eval()
        with torch.no_grad():
            for p in conv.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        x = torch.randn(b, in_c, t, h, w, dtype=torch.float32)
        with torch.no_grad():
            y = conv(x)
        suffix = f"i{in_c}_o{out_c}_k{ks[0]}{ks[1]}{ks[2]}_s{st[0]}{st[1]}{st[2]}_p{pad[0]}{pad[1]}{pad[2]}_b{int(bias)}"
        _save(
            f"conv3d/{suffix}",
            _save_state_dict(
                "conv",
                conv,
                {
                    "in_x": x,
                    "out_y": y.float(),
                    "meta_in_out": _i64(in_c, out_c),
                    "meta_kernel": _i64(*ks),
                    "meta_stride": _i64(*st),
                    "meta_padding": _i64(*pad),
                    "meta_bias": _i64(int(bias)),
                },
            ),
        )


# ---------------------------------------------------------------------------
# Wan VAE primitives: AvgDown3D, DupUp3D, WanRMSNorm, WanUpsample, WanCausalConv3d
# ---------------------------------------------------------------------------


def extract_vae_primitives() -> None:
    from longcat_video.modules.autoencoder_kl_wan import (
        AvgDown3D, DupUp3D, WanRMS_norm, WanUpsample, WanCausalConv3d,
    )
    import torch.nn.functional as F

    print("[vae_primitives]")

    # --- WanRMSNorm (5D inputs, channel_first=True, images=False so gamma is (C,1,1,1)) ---
    for dim, b, t, h, w in [(8, 2, 3, 4, 4), (16, 1, 2, 8, 8)]:
        _set_seed(dim * 100 + b + t + h + w)
        norm = WanRMS_norm(dim=dim, channel_first=True, images=False, bias=True).eval()
        with torch.no_grad():
            norm.gamma.copy_(torch.randn_like(norm.gamma))
            norm.bias.copy_(torch.randn_like(norm.bias))
        x = torch.randn(b, dim, t, h, w, dtype=torch.float32)
        with torch.no_grad():
            y = norm(x)
        _save(
            f"vae_primitives/rmsnorm_d{dim}_b{b}_t{t}_y{h}_x{w}",
            _save_state_dict(
                "norm", norm,
                {"in_x": x, "out_y": y.float(), "meta_dim": _i64(dim)},
            ),
        )

    # --- WanCausalConv3d ---
    # In the VAE, the relevant configs are:
    #   - kernel=(3,1,1) padding=(1,0,0) — pure temporal causal (k=3, pad 2 on the left)
    #   - kernel=(3,3,3) padding=(1,1,1) — usual 3x3x3 with causal time
    #   - kernel=(3,1,1) padding=(0,0,0) stride=(2,1,1) — downsampling temporal causal
    cases = [
        ((3, 1, 1), (1, 1, 1), (1, 0, 0), 4, 8, 1, 6, 5, 5),
        ((3, 3, 3), (1, 1, 1), (1, 1, 1), 8, 8, 1, 4, 4, 4),
        ((3, 1, 1), (2, 1, 1), (0, 0, 0), 4, 4, 1, 5, 4, 4),
    ]
    for ks, st, pad, in_c, out_c, b, t, h, w in cases:
        _set_seed(in_c * 1000 + out_c * 100 + ks[0] + ks[1] + ks[2])
        conv = WanCausalConv3d(in_c, out_c, kernel_size=ks, stride=st, padding=pad).eval()
        with torch.no_grad():
            for p in conv.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        x = torch.randn(b, in_c, t, h, w, dtype=torch.float32)
        with torch.no_grad():
            y = conv(x)
        suffix = f"i{in_c}_o{out_c}_k{ks[0]}{ks[1]}{ks[2]}_s{st[0]}{st[1]}{st[2]}_p{pad[0]}{pad[1]}{pad[2]}"
        _save(
            f"vae_primitives/causal_conv3d_{suffix}",
            _save_state_dict(
                "conv", conv,
                {
                    "in_x": x, "out_y": y.float(),
                    "meta_in_out": _i64(in_c, out_c),
                    "meta_kernel": _i64(*ks),
                    "meta_stride": _i64(*st),
                    "meta_padding": _i64(*pad),
                },
            ),
        )

    # --- AvgDown3D ---
    # factor_t * factor_s * factor_s patches averaged into out_channels groups.
    cases_avg = [
        # (in_c, out_c, factor_t, factor_s, B, T, H, W)
        (4, 4, 2, 2, 1, 4, 6, 6),
        (8, 16, 1, 2, 2, 3, 4, 4),
    ]
    for in_c, out_c, ft, fs, b, t, h, w in cases_avg:
        _set_seed(in_c + out_c + ft + fs + b + t + h + w)
        mod = AvgDown3D(in_c, out_c, factor_t=ft, factor_s=fs).eval()
        x = torch.randn(b, in_c, t, h, w, dtype=torch.float32)
        with torch.no_grad():
            y = mod(x)
        _save(
            f"vae_primitives/avg_down3d_i{in_c}_o{out_c}_ft{ft}_fs{fs}_b{b}_t{t}_y{h}_x{w}",
            {
                "in_x": x, "out_y": y.float(),
                "meta_in_out": _i64(in_c, out_c),
                "meta_factors": _i64(ft, fs),
            },
        )

    # --- DupUp3D --- (with both first_chunk=False and =True)
    cases_dup = [
        # (in_c, out_c, factor_t, factor_s, B, T, H, W, first_chunk)
        (8, 4, 2, 2, 1, 2, 3, 3, False),
        (16, 4, 1, 2, 2, 3, 2, 2, False),
        (8, 4, 2, 2, 1, 2, 3, 3, True),
    ]
    for in_c, out_c, ft, fs, b, t, h, w, fc in cases_dup:
        _set_seed(in_c + out_c + ft + fs + b + t + h + w + int(fc) * 100)
        mod = DupUp3D(in_c, out_c, factor_t=ft, factor_s=fs).eval()
        x = torch.randn(b, in_c, t, h, w, dtype=torch.float32)
        with torch.no_grad():
            y = mod(x, first_chunk=fc)
        _save(
            f"vae_primitives/dup_up3d_i{in_c}_o{out_c}_ft{ft}_fs{fs}_b{b}_t{t}_y{h}_x{w}_fc{int(fc)}",
            {
                "in_x": x, "out_y": y.float(),
                "meta_in_out": _i64(in_c, out_c),
                "meta_factors": _i64(ft, fs),
                "meta_first_chunk": _i64(int(fc)),
            },
        )

    # --- WanUpsample (nearest-exact 2D, scale=2) ---
    # WanUpsample only handles 4D inputs (spatial). The Wan VAE applies it
    # after reshaping (B, C, T, H, W) → (B*T, C, H, W).
    for c, b, h, w in [(4, 2, 5, 5), (8, 1, 3, 7)]:
        _set_seed(c + b + h + w)
        up = WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact")
        x = torch.randn(b, c, h, w, dtype=torch.float32)
        with torch.no_grad():
            y = up(x)
        _save(
            f"vae_primitives/upsample_nearest_exact_c{c}_b{b}_h{h}_w{w}",
            {"in_x": x, "out_y": y.float(), "meta_chw": _i64(c, h, w)},
        )


# ---------------------------------------------------------------------------
# Wan VAE blocks: WanResidualBlock, WanAttentionBlock, WanResample
# ---------------------------------------------------------------------------


def extract_vae_blocks() -> None:
    from longcat_video.modules.autoencoder_kl_wan import (
        WanResidualBlock, WanAttentionBlock, WanResample,
    )

    print("[vae_blocks]")

    # --- WanResidualBlock ---
    # Includes shortcut-Conv3d case (in != out) and Identity-shortcut (in == out).
    cases_res = [
        # (in_dim, out_dim, B, T, H, W)
        (8, 8, 1, 4, 6, 6),    # Identity shortcut
        (8, 16, 1, 3, 4, 4),   # Conv3d shortcut
    ]
    for in_d, out_d, b, t, h, w in cases_res:
        _set_seed(in_d + out_d + b + t + h + w)
        res = WanResidualBlock(in_d, out_d).eval()
        with torch.no_grad():
            for p in res.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        x = torch.randn(b, in_d, t, h, w, dtype=torch.float32)
        with torch.no_grad():
            y = res(x)  # feat_cache=None default
        _save(
            f"vae_blocks/residual_i{in_d}_o{out_d}_b{b}_t{t}_y{h}_x{w}",
            _save_state_dict(
                "res", res,
                {
                    "in_x": x, "out_y": y.float(),
                    "meta_in_out": _i64(in_d, out_d),
                },
            ),
        )

    # --- WanAttentionBlock --- (channel-first single-head spatial-only attn)
    for dim, b, t, h, w in [(8, 1, 2, 5, 5), (16, 2, 1, 4, 4)]:
        _set_seed(dim + b + t + h + w)
        att = WanAttentionBlock(dim).eval()
        with torch.no_grad():
            for p in att.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        x = torch.randn(b, dim, t, h, w, dtype=torch.float32)
        with torch.no_grad():
            y = att(x)
        _save(
            f"vae_blocks/attention_d{dim}_b{b}_t{t}_y{h}_x{w}",
            _save_state_dict(
                "att", att,
                {
                    "in_x": x, "out_y": y.float(),
                    "meta_dim": _i64(dim),
                },
            ),
        )

    # --- WanResample 2D modes (no temporal cache needed) ---
    for mode_name, mode, in_t, in_h, in_w, dim in [
        ("upsample2d", "upsample2d", 2, 4, 4, 8),
        ("downsample2d", "downsample2d", 2, 8, 8, 8),
    ]:
        _set_seed(hash(mode_name) & 0xffff)
        rs = WanResample(dim=dim, mode=mode).eval()
        with torch.no_grad():
            for p in rs.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        x = torch.randn(1, dim, in_t, in_h, in_w, dtype=torch.float32)
        with torch.no_grad():
            y = rs(x)  # feat_cache=None
        _save(
            f"vae_blocks/resample_{mode_name}_d{dim}",
            _save_state_dict(
                "rs", rs,
                {
                    "in_x": x, "out_y": y.float(),
                    "meta_dim": _i64(dim),
                    "meta_shape": _i64(1, dim, in_t, in_h, in_w),
                },
            ),
        )

    # --- WanResample 3D modes (chunked sequential calls + feat_cache) ---
    # Reproduce the encoder/decoder per-chunk pattern: first call is a single
    # frame, subsequent calls are 4-frame chunks. (1-frame chunks would
    # underrun downsample3d's time_conv whose kernel=3/stride=2.)
    chunk_sizes = [1, 4, 4]
    n_chunks = len(chunk_sizes)
    for mode_name, mode, dim in [("upsample3d", "upsample3d", 8), ("downsample3d", "downsample3d", 8)]:
        _set_seed(hash((mode_name, dim)) & 0xffff)
        rs = WanResample(dim=dim, mode=mode).eval()
        with torch.no_grad():
            for p in rs.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        n_slots = sum(1 for m in rs.modules() if m.__class__.__name__ == "WanCausalConv3d")
        feat_cache = [None] * n_slots

        # Use a fixed spatial size per chunk so outputs are easy to read in Rust.
        h, w = 4, 4
        inputs = []
        outputs = []
        for chunk_size in chunk_sizes:
            feat_idx = [0]
            x = torch.randn(1, dim, chunk_size, h, w, dtype=torch.float32)
            inputs.append(x.clone())
            with torch.no_grad():
                y = rs(x, feat_cache=feat_cache, feat_idx=feat_idx)
            outputs.append(y.float().clone())

        tensors = _save_state_dict("rs", rs, {
            "meta_dim": _i64(dim),
            "meta_n_chunks": _i64(n_chunks),
            "meta_n_slots": _i64(n_slots),
            "meta_chunk_sizes": _i64(*chunk_sizes),
        })
        # Pack per-chunk i/o as named tensors since chunk T varies.
        for i, (xc, yc) in enumerate(zip(inputs, outputs)):
            tensors[f"in_chunk{i}"] = xc.contiguous()
            tensors[f"out_chunk{i}"] = yc.contiguous()
        _save(f"vae_blocks/resample_{mode_name}_d{dim}_chunks", tensors)


# ---------------------------------------------------------------------------
# Wan VAE structural blocks: WanMidBlock, WanResidualDown/UpBlock, WanUpBlock
# ---------------------------------------------------------------------------


def _count_causal(module) -> int:
    return sum(1 for m in module.modules() if m.__class__.__name__ == "WanCausalConv3d")


def _run_chunked(module, chunk_sizes, dim, h, w, kwargs_extra=None, x_seed=12345):
    """Run a module on a sequence of chunks with a fresh feat_cache.
    Returns (n_slots, inputs, outputs)."""
    n_slots = _count_causal(module)
    feat_cache = [None] * n_slots
    inputs, outputs = [], []
    torch.manual_seed(x_seed)
    for i, cs in enumerate(chunk_sizes):
        feat_idx = [0]
        x = torch.randn(1, dim, cs, h, w, dtype=torch.float32)
        inputs.append(x.clone())
        extra = {}
        if kwargs_extra is not None:
            extra = kwargs_extra(i, cs)
        with torch.no_grad():
            y = module(x, feat_cache=feat_cache, feat_idx=feat_idx, **extra)
        outputs.append(y.float().clone())
    return n_slots, inputs, outputs


def _save_chunked(rel, module, n_slots, inputs, outputs, dim, chunk_sizes, extra_meta=None):
    tensors = _save_state_dict("m", module, {
        "meta_dim": _i64(dim),
        "meta_n_chunks": _i64(len(chunk_sizes)),
        "meta_n_slots": _i64(n_slots),
        "meta_chunk_sizes": _i64(*chunk_sizes),
    })
    if extra_meta is not None:
        tensors.update(extra_meta)
    for i, (xc, yc) in enumerate(zip(inputs, outputs)):
        tensors[f"in_chunk{i}"] = xc.contiguous()
        tensors[f"out_chunk{i}"] = yc.contiguous()
    _save(rel, tensors)


def extract_vae_structural() -> None:
    from longcat_video.modules.autoencoder_kl_wan import (
        WanMidBlock, WanResidualDownBlock, WanResidualUpBlock, WanUpBlock,
    )

    print("[vae_structural]")

    # --- WanMidBlock --- (resnet[0] -> for each attn: attn -> resnet[1+])
    for dim, num_layers in [(8, 1), (16, 1)]:
        _set_seed(dim * 10 + num_layers)
        mb = WanMidBlock(dim=dim, num_layers=num_layers).eval()
        with torch.no_grad():
            for p in mb.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        chunk_sizes = [1, 4]
        n_slots, ins, outs = _run_chunked(mb, chunk_sizes, dim, 4, 4)
        _save_chunked(
            f"vae_structural/midblock_d{dim}_layers{num_layers}",
            mb, n_slots, ins, outs, dim, chunk_sizes,
        )

    # --- WanResidualDownBlock --- (residual stack + optional downsample + avg_shortcut)
    for in_d, out_d, num_res, temp_down, down_flag in [
        (4, 8, 2, True, True),    # full path with downsample3d
        (8, 8, 1, False, False),  # no downsample
    ]:
        _set_seed(in_d * 100 + out_d + num_res + int(temp_down) + int(down_flag))
        rdb = WanResidualDownBlock(
            in_d, out_d, dropout=0.0, num_res_blocks=num_res,
            temperal_downsample=temp_down, down_flag=down_flag,
        ).eval()
        with torch.no_grad():
            for p in rdb.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        chunk_sizes = [1, 4]
        n_slots, ins, outs = _run_chunked(rdb, chunk_sizes, in_d, 4, 4)
        _save_chunked(
            f"vae_structural/resdown_i{in_d}_o{out_d}_r{num_res}_td{int(temp_down)}_d{int(down_flag)}",
            rdb, n_slots, ins, outs, in_d, chunk_sizes,
            extra_meta={"meta_in_out": _i64(in_d, out_d), "meta_num_res": _i64(num_res),
                        "meta_flags": _i64(int(temp_down), int(down_flag))},
        )

    # --- WanResidualUpBlock --- (resnet stack + optional upsample + avg_shortcut)
    # first_chunk kwarg defaults to False for all but the first call.
    for in_d, out_d, num_res, temp_up, up_flag in [
        (8, 4, 2, True, True),
        (8, 8, 1, False, False),
    ]:
        _set_seed(in_d * 100 + out_d + num_res + int(temp_up) + int(up_flag))
        rub = WanResidualUpBlock(
            in_dim=in_d, out_dim=out_d, num_res_blocks=num_res, dropout=0.0,
            temperal_upsample=temp_up, up_flag=up_flag,
        ).eval()
        with torch.no_grad():
            for p in rub.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        chunk_sizes = [1, 4, 4]
        def kw(i, cs):
            return {"first_chunk": i == 0}
        n_slots, ins, outs = _run_chunked(
            rub, chunk_sizes, in_d, 4, 4, kwargs_extra=kw,
        )
        _save_chunked(
            f"vae_structural/resup_i{in_d}_o{out_d}_r{num_res}_tu{int(temp_up)}_u{int(up_flag)}",
            rub, n_slots, ins, outs, in_d, chunk_sizes,
            extra_meta={"meta_in_out": _i64(in_d, out_d), "meta_num_res": _i64(num_res),
                        "meta_flags": _i64(int(temp_up), int(up_flag))},
        )

    # --- WanUpBlock --- (non-residual variant; resnet stack + optional upsample)
    for in_d, out_d, num_res, mode in [
        (8, 8, 2, "upsample3d"),
        (8, 4, 1, "upsample2d"),
        (8, 8, 1, None),  # no upsampler
    ]:
        _set_seed(in_d * 1000 + out_d + num_res + (hash(mode) & 0xff))
        ub = WanUpBlock(
            in_dim=in_d, out_dim=out_d, num_res_blocks=num_res,
            dropout=0.0, upsample_mode=mode,
        ).eval()
        with torch.no_grad():
            for p in ub.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        chunk_sizes = [1, 4, 4]
        def kw(i, cs):
            return {}
        n_slots, ins, outs = _run_chunked(
            ub, chunk_sizes, in_d, 4, 4, kwargs_extra=kw,
        )
        mode_tag = mode if mode is not None else "none"
        _save_chunked(
            f"vae_structural/upblock_i{in_d}_o{out_d}_r{num_res}_m{mode_tag}",
            ub, n_slots, ins, outs, in_d, chunk_sizes,
            extra_meta={"meta_in_out": _i64(in_d, out_d), "meta_num_res": _i64(num_res),
                        "meta_mode": _i64(0 if mode is None else (1 if mode == "upsample2d" else 2))},
        )


# ---------------------------------------------------------------------------
# Wan VAE encoder / decoder (small configs)
# ---------------------------------------------------------------------------


def extract_vae_encoder_decoder() -> None:
    from longcat_video.modules.autoencoder_kl_wan import (
        WanEncoder3d, WanDecoder3d,
    )

    print("[vae_encoder_decoder]")

    # Two configs: residual (wan 2.2) and non-residual (wan 2.1).
    for is_residual in [False, True]:
        suffix = "residual" if is_residual else "vanilla"

        # --- Encoder ---
        _set_seed(7777 + int(is_residual))
        enc = WanEncoder3d(
            in_channels=3,
            dim=16,
            z_dim=4,
            dim_mult=[1, 2, 2],
            num_res_blocks=1,
            attn_scales=[],
            temperal_downsample=[True, False],
            dropout=0.0,
            is_residual=is_residual,
        ).eval()
        with torch.no_grad():
            for p in enc.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
        chunk_sizes = [1, 4, 4]
        n_slots, ins, outs = _run_chunked(enc, chunk_sizes, 3, 8, 8)
        _save_chunked(
            f"vae_pipeline/encoder_{suffix}",
            enc, n_slots, ins, outs, 3, chunk_sizes,
            extra_meta={"meta_z_dim": _i64(4), "meta_is_residual": _i64(int(is_residual))},
        )

        # --- Decoder ---
        _set_seed(9999 + int(is_residual))
        dec = WanDecoder3d(
            dim=16,
            z_dim=4,
            dim_mult=[1, 2, 2],
            num_res_blocks=1,
            attn_scales=[],
            temperal_upsample=[False, True],
            dropout=0.0,
            out_channels=3,
            is_residual=is_residual,
        ).eval()
        with torch.no_grad():
            for p in dec.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
        # Decoder is called one latent frame at a time per the upstream loop.
        chunk_sizes = [1, 1, 1, 1]

        def kw(i, cs):
            return {"first_chunk": i == 0}

        n_slots, ins, outs = _run_chunked(
            dec, chunk_sizes, 4, 4, 4, kwargs_extra=kw,
        )
        _save_chunked(
            f"vae_pipeline/decoder_{suffix}",
            dec, n_slots, ins, outs, 4, chunk_sizes,
            extra_meta={"meta_out_channels": _i64(3), "meta_is_residual": _i64(int(is_residual))},
        )


# ---------------------------------------------------------------------------
# AutoencoderKLWan end-to-end (patchify + encode + decode + clamp)
# ---------------------------------------------------------------------------


def extract_autoencoder():
    from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan

    print("[autoencoder]")
    for is_residual in [False, True]:
        suffix = "residual" if is_residual else "vanilla"
        _set_seed(31415 + int(is_residual))
        vae = AutoencoderKLWan(
            base_dim=16, decoder_base_dim=16,
            z_dim=4,
            dim_mult=[1, 2, 2],
            num_res_blocks=1,
            attn_scales=[],
            temperal_downsample=[True, False],
            dropout=0.0,
            in_channels=3,
            out_channels=3,
            patch_size=None,  # patchify disabled for simplicity
            is_residual=is_residual,
        ).eval()
        with torch.no_grad():
            for p in vae.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
        # Encode-then-decode roundtrip on a small video.
        x = torch.randn(1, 3, 5, 8, 8, dtype=torch.float32)
        with torch.no_grad():
            posterior = vae._encode(x)
            # posterior shape: (B, 2*z_dim, T_lat, H_lat, W_lat).
            # We capture both the posterior tensor and a decode of a known z.
            # Take the mean half (first z_dim channels) as a deterministic
            # latent to decode.
            # Detach + clone so the safetensors writer doesn't see it
            # sharing storage with `out_posterior`.
            z = posterior[:, :vae.z_dim].detach().clone().contiguous()
            recon = vae._decode(z).sample
        tensors = _save_state_dict("vae", vae, {
            "in_x": x,
            "out_posterior": posterior.float(),
            "in_z": z.float(),
            "out_recon": recon.float(),
            "meta_z_dim": _i64(vae.z_dim),
            "meta_is_residual": _i64(int(is_residual)),
        })
        _save(f"autoencoder/roundtrip_{suffix}", tensors)


def extract_diagonal_gaussian():
    print("[diagonal_gaussian]")
    # parameters shape: (B, 2*z_dim, T_lat, H_lat, W_lat). We capture
    # mean/std/sample-shape parity (the random sample itself isn't
    # bit-exact across RNGs, but std and mean are deterministic).
    cases = [
        (1, 4, 2, 4, 4),
        (2, 8, 3, 3, 3),
    ]
    for b, z, t, h, w in cases:
        _set_seed(b * 1000 + z * 100 + t + h + w)
        params = torch.randn(b, 2 * z, t, h, w, dtype=torch.float32)
        # Build the upstream object manually and capture mean/logvar/std.
        # clone() so safetensors doesn't see them sharing storage with params.
        mean, logvar = torch.chunk(params, 2, dim=1)
        logvar = torch.clamp(logvar, -30.0, 20.0)
        std = torch.exp(0.5 * logvar)
        _save(
            f"diagonal_gaussian/params_b{b}_z{z}_t{t}_h{h}_w{w}",
            {
                "in_parameters": params,
                "out_mean": mean.clone().contiguous(),
                "out_logvar_clamped": logvar.clone().contiguous(),
                "out_std": std.clone().contiguous(),
                "meta_z_dim": _i64(z),
                "meta_shape": _i64(b, z, t, h, w),
            },
        )


def extract_avatar_dit_full():
    """Full top-level forward, including the audio_embs preprocessing
    pipeline. Compared to extract_avatar_dit (which bypasses preprocessing),
    this pins the rearrange dance: first_frame slice, latter (n_t × vae_scale)
    reshape, middle_index slicing, concat, audio_proj, tail trim, (b t)-fold."""
    _patch_attention_for_dense()
    from longcat_video.modules.avatar.longcat_video_dit_avatar import (
        LongCatVideoAvatarTransformer3DModel,
    )

    print("[avatar_dit_full]")
    # Shrink config: hidden=32, depth=2, vae_scale=4, audio_window=5, N_t=2.
    # Then T_audio = 1 + (N_t-1)*vae_scale = 1 + 1*4 = 5 frames at fine grid.
    # audio_proj output has 1 + audio_n_t = 1 + 1 = 2 frames; tail trim leaves
    # all 2 (== N_t=2). After (b t)-fold: (B*2, context_tokens, output_dim).
    hidden = 32
    depth = 2
    n_heads = 2
    mlp_ratio = 4
    adaln_dim = 16
    caption_ch = 16
    output_dim = 24
    audio_channel = 8
    intermediate_dim = 8
    audio_block = 5
    context_tokens = 6
    vae_scale = 4
    audio_window = 5
    b, t, h, w, m_text = 1, 2, 4, 4, 5

    _set_seed(hidden * 100 + depth * 10 + n_heads + b + t)
    model = LongCatVideoAvatarTransformer3DModel(
        in_channels=16,
        out_channels=16,
        hidden_size=hidden,
        depth=depth,
        num_heads=n_heads,
        caption_channels=caption_ch,
        mlp_ratio=mlp_ratio,
        adaln_tembed_dim=adaln_dim,
        frequency_embedding_size=128,
        patch_size=(1, 2, 2),
        enable_flashattn3=False,
        enable_flashattn2=False,
        enable_xformers=True,
        enable_bsa=False,
        bsa_params=None,
        cp_split_hw=[1, 1],
        text_tokens_zero_pad=False,
        audio_window=audio_window,
        audio_block=audio_block,
        audio_channel=audio_channel,
        intermediate_dim=intermediate_dim,
        output_dim=output_dim,
        context_tokens=context_tokens,
        vae_scale=vae_scale,
        audio_prenorm=False,
        class_range=24,
        class_interval=4,
    ).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.02)

    # Audio: 1 + (N_t-1)*vae_scale = 5 frames at fine temporal grid.
    t_audio = 1 + (t - 1) * vae_scale
    x = torch.randn(b, 16, t, h, w, dtype=torch.float32)
    timestep = torch.randn(b, dtype=torch.float32) * 100.0
    enc = torch.randn(b, 1, m_text, caption_ch, dtype=torch.float32)
    audio_embs = torch.randn(
        b, t_audio, audio_window, audio_block, audio_channel,
        dtype=torch.float32,
    )

    # Drive the real forward (text-to-video, no kv_cache, no multitalk).
    with torch.no_grad():
        out = model(
            x, timestep, enc,
            encoder_attention_mask=None,
            num_cond_latents=0,
            return_kv=False,
            kv_cache_dict={},
            skip_crs_attn=False,
            offload_kv_cache=False,
            audio_embs=audio_embs,
            num_ref_latents=None,
            ref_img_index=None,
            mask_frame_range=None,
            ref_target_masks=None,
        )

    tensors = _save_state_dict("model", model, {
        "in_x": x,
        "in_timestep": timestep,
        "in_enc": enc,
        "in_audio_embs": audio_embs,
        "out_y": out.float(),
        "meta_hidden": _i64(hidden),
        "meta_depth": _i64(depth),
        "meta_num_heads": _i64(n_heads),
        "meta_mlp_ratio": _i64(mlp_ratio),
        "meta_adaln_dim": _i64(adaln_dim),
        "meta_caption_ch": _i64(caption_ch),
        "meta_output_dim": _i64(output_dim),
        "meta_audio_window": _i64(audio_window),
        "meta_audio_block": _i64(audio_block),
        "meta_audio_channel": _i64(audio_channel),
        "meta_intermediate_dim": _i64(intermediate_dim),
        "meta_context_tokens": _i64(context_tokens),
        "meta_vae_scale": _i64(vae_scale),
        "meta_b_t_h_w": _i64(b, t, h, w),
        "meta_m_text": _i64(m_text),
        "meta_t_audio": _i64(t_audio),
    })
    _save(
        f"avatar_dit_full/t2v_h{hidden}_d{depth}_b{b}_t{t}_y{h}_x{w}_taudio{t_audio}",
        tensors,
    )


def extract_avatar_dit():
    """Top-level LongCatVideoAvatarTransformer3DModel — text-to-video forward
    with pre-prepared audio_hidden_states (we bypass the audio preprocessing
    pipeline for this commit and pin the block-stack composition first)."""
    _patch_attention_for_dense()
    from longcat_video.modules.avatar.longcat_video_dit_avatar import (
        LongCatVideoAvatarTransformer3DModel,
    )

    print("[avatar_dit]")
    cases = [
        # (hidden, depth, num_heads, mlp_ratio, adaln_dim, caption_ch, output_dim,
        #  B, T, H, W, M_text, M_audio, vae_scale)
        (32, 2, 2, 4, 16, 16, 24, 1, 2, 4, 4, 5, 6, 4),
    ]
    for (
        hidden, depth, n_heads, mlp_ratio, adaln_dim,
        caption_ch, output_dim, b, t, h, w, m_text, m_audio, vae_scale,
    ) in cases:
        _set_seed(hidden * 100 + depth * 10 + n_heads + b + t + h + w + m_text + m_audio)
        model = LongCatVideoAvatarTransformer3DModel(
            in_channels=16,
            out_channels=16,
            hidden_size=hidden,
            depth=depth,
            num_heads=n_heads,
            caption_channels=caption_ch,
            mlp_ratio=mlp_ratio,
            adaln_tembed_dim=adaln_dim,
            frequency_embedding_size=128,
            patch_size=(1, 2, 2),
            enable_flashattn3=False,
            enable_flashattn2=False,
            enable_xformers=True,
            enable_bsa=False,
            bsa_params=None,
            cp_split_hw=[1, 1],
            text_tokens_zero_pad=False,
            audio_window=5,
            audio_block=5,
            audio_channel=8,
            intermediate_dim=8,
            output_dim=output_dim,
            context_tokens=m_audio,
            vae_scale=vae_scale,
            audio_prenorm=False,
            class_range=24,
            class_interval=4,
        ).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(torch.randn_like(p) * 0.02)

        # Inputs: latent volume, scalar timestep, text cond, pre-built audio.
        x = torch.randn(b, 16, t, h, w, dtype=torch.float32)
        timestep = torch.randn(b, dtype=torch.float32) * 100.0
        enc = torch.randn(b, 1, m_text, caption_ch, dtype=torch.float32)
        # Pre-built audio_hidden_states in the (B*T, M, C) shape the block sees.
        # We can't easily synthesize this from audio_embs without running the
        # whole preprocessing pipeline; the upstream forward bakes that
        # together with the block stack. To pin just the block stack we
        # monkey-patch the forward to skip the audio preprocessing.
        audio_hidden = torch.randn(b * t, m_audio, output_dim, dtype=torch.float32)

        # Monkey-patch the model's forward to consume pre-built audio_hidden.
        # We replicate the *body* of the upstream forward minus the audio
        # rearrange dance, so the fixture pins the structural composition
        # (x_embedder → t_embedder → y_embedder → blocks → final_layer →
        #  unpatchify) plus block-level audio consumption.
        import types
        from einops import rearrange

        def patched_forward(self, hidden_states, timestep, encoder_hidden_states,
                            audio_hidden_states, **_):
            B, _, T, H, W = hidden_states.shape
            N_t = T // self.patch_size[0]
            N_h = H // self.patch_size[1]
            N_w = W // self.patch_size[2]

            if len(timestep.shape) == 1:
                timestep = timestep.unsqueeze(1).expand(-1, N_t)

            dtype = self.x_embedder.proj.weight.dtype
            hidden_states = hidden_states.to(dtype)
            timestep = timestep.to(dtype)
            encoder_hidden_states = encoder_hidden_states.to(dtype)

            hidden_states = self.x_embedder(hidden_states)
            import torch.amp as amp
            with amp.autocast(device_type='cuda', dtype=torch.float32):
                t_emb = self.t_embedder(timestep.float().flatten(), dtype=torch.float32).reshape(B, N_t, -1)
            encoder_hidden_states = self.y_embedder(encoder_hidden_states)

            # No encoder_attention_mask in this fixture.
            y_seqlens = [encoder_hidden_states.shape[2]] * encoder_hidden_states.shape[0]
            encoder_hidden_states = encoder_hidden_states.squeeze(1).view(1, -1, hidden_states.shape[-1])
            # No CP split.

            for block in self.blocks:
                hidden_states = block(
                    hidden_states, encoder_hidden_states, t_emb, y_seqlens,
                    (N_t, N_h, N_w),
                    0,        # num_cond_latents (t2v)
                    False,    # return_kv
                    None,     # kv_cache
                    False,    # skip_crs_attn
                    None,     # num_ref_latents
                    audio_hidden_states,
                    None, None, None, None,
                )
            hidden_states = self.final_layer(hidden_states, t_emb, (N_t, N_h, N_w))
            hidden_states = self.unpatchify(hidden_states, N_t, N_h, N_w)
            return hidden_states.to(torch.float32)

        model.forward = types.MethodType(patched_forward, model)
        with torch.no_grad():
            out = model.forward(x, timestep, enc, audio_hidden)

        # Use a flat key→tensor dict like the existing fixtures so callers
        # can drive VarBuilder::from_tensors and walk the model tree.
        tensors = _save_state_dict("model", model, {
            "in_x": x,
            "in_timestep": timestep,
            "in_enc": enc,
            "in_audio_hidden": audio_hidden,
            "out_y": out.float(),
            "meta_hidden": _i64(hidden),
            "meta_depth": _i64(depth),
            "meta_num_heads": _i64(n_heads),
            "meta_mlp_ratio": _i64(mlp_ratio),
            "meta_adaln_dim": _i64(adaln_dim),
            "meta_caption_ch": _i64(caption_ch),
            "meta_output_dim": _i64(output_dim),
            "meta_b_t_h_w": _i64(b, t, h, w),
            "meta_m_text": _i64(m_text),
            "meta_m_audio": _i64(m_audio),
            "meta_vae_scale": _i64(vae_scale),
        })
        _save(
            f"avatar_dit/t2v_h{hidden}_d{depth}_b{b}_t{t}_y{h}_x{w}",
            tensors,
        )


def extract_avatar_dit_block():
    # Patch the base MultiHeadCrossAttention (text cross-attn) to use dense
    # torch SDPA — the upstream variable-length path needs xformers.ops.fmha
    # which the stub doesn't carry.
    _patch_attention_for_dense()

    from longcat_video.modules.avatar.longcat_video_dit_avatar import (
        LongCatAvatarSingleStreamBlock,
    )

    print("[avatar_dit_block]")
    # Match the avatar checkpoint config at a smaller scale.
    cases = [
        # (hidden_size, num_heads, mlp_ratio, adaln_tembed_dim, output_dim,
        #  B, T, H, W, M_text, M_audio)
        (32, 2, 4, 16, 24, 1, 2, 4, 4, 5, 6),
        (64, 4, 4, 32, 32, 2, 2, 3, 3, 6, 4),
    ]
    for (
        hidden, n_heads, mlp_ratio, adaln_dim, output_dim,
        b, t, h, w, m_text, m_audio,
    ) in cases:
        _set_seed(hidden * 100 + n_heads * 10 + b + t + h + w + m_text + m_audio)
        block = LongCatAvatarSingleStreamBlock(
            hidden_size=hidden,
            num_heads=n_heads,
            mlp_ratio=mlp_ratio,
            adaln_tembed_dim=adaln_dim,
            enable_flashattn3=False,
            enable_flashattn2=False,
            enable_xformers=True,  # stubbed → torch SDPA
            enable_bsa=False,
            bsa_params=None,
            cp_split_hw=[1, 1],
            output_dim=output_dim,
            audio_prenorm=False,  # checkpoint config
            class_range=24,
            class_interval=4,
        ).eval()
        with torch.no_grad():
            for p in block.parameters():
                p.copy_(torch.randn_like(p) * 0.05)

        x = torch.randn(b, t * h * w, hidden, dtype=torch.float32)
        y = torch.randn(b, m_text, hidden, dtype=torch.float32)
        t_emb = torch.randn(b, t, adaln_dim, dtype=torch.float32)
        audio = torch.randn(b * t, m_audio, output_dim, dtype=torch.float32)
        y_seqlen = [m_text] * b
        with torch.no_grad():
            out = block(
                x, y, t_emb, y_seqlen,
                latent_shape=(t, h, w),
                num_cond_latents=0,  # text-to-video
                return_kv=False,
                kv_cache=None,
                skip_crs_attn=False,
                num_ref_latents=None,
                audio_hidden_states=audio,
                ref_img_index=None,
                mask_frame_range=None,
                token_ref_target_masks=None,
                human_num=None,
            )

        tensors = _save_state_dict("block", block, {
            "in_x": x,
            "in_y": y,
            "in_t": t_emb,
            "in_audio": audio,
            "out_y": out.float(),
            "meta_hidden": _i64(hidden),
            "meta_num_heads": _i64(n_heads),
            "meta_mlp_ratio": _i64(mlp_ratio),
            "meta_adaln_dim": _i64(adaln_dim),
            "meta_output_dim": _i64(output_dim),
            "meta_b_t_h_w": _i64(b, t, h, w),
            "meta_m_text": _i64(m_text),
            "meta_m_audio": _i64(m_audio),
        })
        _save(
            f"avatar_dit_block/t2v_h{hidden}_nh{n_heads}_b{b}_t{t}_y{h}_x{w}",
            tensors,
        )


def extract_avatar_audio_proj():
    from longcat_video.modules.avatar.blocks import AudioProjModel

    print("[avatar_audio_proj]")
    # Match the avatar checkpoint shape ratios at a smaller scale:
    #   seq_len=5, seq_len_vf=8, blocks=5, channels=1280,
    #   intermediate_dim=512, output_dim=768, context_tokens=32.
    # Here we shrink dims by 8-16x for fast fixtures but keep all relative
    # divisibility intact.
    cases = [
        # (seq_len, seq_len_vf, blocks, channels, intermediate, output, context_tokens, B, F1, F2)
        (5, 8, 5, 16, 32, 24, 4, 1, 2, 3),
        (3, 6, 4, 12, 24, 16, 2, 2, 1, 2),
    ]
    for sl, slvf, blk, ch, itd, od, ctk, b, f1, f2 in cases:
        _set_seed(sl * 1000 + slvf * 100 + blk * 10 + ch + b + f1 + f2)
        mod = AudioProjModel(
            seq_len=sl,
            seq_len_vf=slvf,
            blocks=blk,
            channels=ch,
            intermediate_dim=itd,
            output_dim=od,
            context_tokens=ctk,
            norm_output_audio=True,
        ).eval()
        with torch.no_grad():
            for p in mod.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
        # Inputs match the forward's "bz f w b c" expectation.
        audio_embeds = torch.randn(b, f1, sl, blk, ch, dtype=torch.float32)
        audio_embeds_vf = torch.randn(b, f2, slvf, blk, ch, dtype=torch.float32)
        with torch.no_grad():
            out = mod(audio_embeds, audio_embeds_vf)
        tensors = _save_state_dict("mod", mod, {
            "in_audio": audio_embeds,
            "in_audio_vf": audio_embeds_vf,
            "out_y": out.float(),
            "meta_seq_len": _i64(sl),
            "meta_seq_len_vf": _i64(slvf),
            "meta_blocks": _i64(blk),
            "meta_channels": _i64(ch),
            "meta_intermediate": _i64(itd),
            "meta_output_dim": _i64(od),
            "meta_context_tokens": _i64(ctk),
            "meta_b_f1_f2": _i64(b, f1, f2),
        })
        _save(
            f"avatar_audio_proj/forward_sl{sl}_slvf{slvf}_b{blk}_c{ch}_b{b}_f{f1}_{f2}",
            tensors,
        )


def extract_avatar_attention():
    """The avatar `Attention` class adds branches for multitalk, BSA, kv_cache,
    and reference-image conditioning. None of those fire on the text-to-video
    path (num_cond_latents=None, ref_target_masks=None, return_kv=False), so
    the math should be identical to the base `attention.Attention`. This
    fixture pins that down: a vanilla forward through avatar.Attention with
    matching state-dict shape to the base, and we expect the base Rust
    `Attention` to reproduce the output."""
    from longcat_video.modules.avatar.attention import Attention as AvatarAttention

    print("[avatar_attention]")
    cases = [
        # (dim, num_heads, B, T, H, W)
        (64, 4, 1, 2, 4, 4),
        (128, 8, 1, 2, 4, 4),
    ]
    for dim, num_heads, b, t, h, w in cases:
        _set_seed(dim * 100 + num_heads * 10 + b + t + h + w)
        attn = AvatarAttention(
            dim=dim,
            num_heads=num_heads,
            enable_flashattn3=False,
            enable_flashattn2=False,
            enable_xformers=True,  # stubbed to torch SDPA
            enable_bsa=False,
            bsa_params=None,
            cp_split_hw=[1, 1],  # avatar rope_3d unconditionally subscripts this
        ).eval()
        with torch.no_grad():
            for p in attn.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        x = torch.randn(b, t * h * w, dim, dtype=torch.float32)
        with torch.no_grad():
            # Text-to-video, no multitalk: returns (x, x_ref_attn_map=None).
            y, ref_map = attn(x, shape=(t, h, w))
        assert ref_map is None, "ref_map should be None on the t2v path"

        tensors = _save_state_dict("attn", attn, {
            "in_x": x,
            "out_y": y.float(),
            "meta_dim": _i64(dim),
            "meta_num_heads": _i64(num_heads),
            "meta_grid": _i64(t, h, w),
        })
        _save(
            f"avatar_attention/t2v_d{dim}_h{num_heads}_t{t}_y{h}_x{w}",
            tensors,
        )


def extract_avatar_single_stream_attn():
    from longcat_video.modules.avatar.attention import SingleStreamAttention

    print("[avatar_single_stream_attn]")
    # Text-to-video path: num_cond_latents=None, x_ref_attn_map=None,
    # human_num=None — the only branch the initial Rust port handles.
    # The checkpoint uses qkv_bias=True, qk_norm=True. Class range params
    # do not affect this path (only multitalk uses them) but we keep them
    # at the config defaults for state-dict shape parity.
    cases = [
        # (dim, encoder_dim, num_heads, B, N_t, S_video, M_audio)
        (32, 16, 2, 1, 2, 6, 4),
        (64, 24, 4, 2, 3, 5, 8),
        (128, 32, 8, 1, 2, 8, 6),
    ]
    for dim, enc_dim, num_heads, b, n_t, s, m in cases:
        _set_seed(dim * 100 + num_heads * 10 + b + n_t + s + m)
        attn = SingleStreamAttention(
            dim=dim,
            encoder_hidden_states_dim=enc_dim,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=True,
            class_range=24,
            class_interval=4,
            cp_split_hw=None,
            enable_flashattn3=False,
            enable_flashattn2=False,
            # Use xformers for the reference: it gives the dense softmax that
            # the candle SDPA fallback also computes, with no flash-specific
            # numerical drift. The Rust port's "scaled_dot_product_attention"
            # helper matches this math.
            enable_xformers=True,
        ).eval()
        # Random-init all parameters (no checkpoint here).
        with torch.no_grad():
            for p in attn.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
        # Inputs: x is (B, N, C) with N=N_t*S; cond is (B*N_t, M, C_a).
        x = torch.randn(b, n_t * s, dim, dtype=torch.float32)
        cond = torch.randn(b * n_t, m, enc_dim, dtype=torch.float32)
        with torch.no_grad():
            # _, output = attn(x, cond, shape=(N_t, ...), num_cond_latents=None)
            # The shape tuple's first entry is N_t; downstream uses only [0].
            _none, output = attn(x, cond, shape=(n_t, 1, 1), num_cond_latents=None)
        # Save state dict + IO + meta under the `weight.<name>` convention
        # used by the other attention/blocks fixtures.
        tensors = _save_state_dict("attn", attn, {
            "in_x": x,
            "in_cond": cond,
            "out_y": output.float(),
            "meta_dim": _i64(dim),
            "meta_enc_dim": _i64(enc_dim),
            "meta_num_heads": _i64(num_heads),
            "meta_n_t": _i64(n_t),
            "meta_s": _i64(s),
            "meta_m": _i64(m),
        })
        _save(
            f"avatar_single_stream_attn/t2v_d{dim}_enc{enc_dim}_h{num_heads}_b{b}_t{n_t}_s{s}_m{m}",
            tensors,
        )


def extract_get_attn_map_with_target():
    """Multitalk-mode `get_attn_map_with_target` parity. The real Python
    function lives in `audio_process/torch_utils.py` which is stubbed at
    module-load time for aarch64 compatibility. We inline a clean copy of
    its math here (drop `@torch.compile` to keep extraction deterministic
    on first-call) and dump (inputs, output) pairs the Rust port asserts
    `allclose` against."""

    print("[get_attn_map_with_target]")

    def calculate_x_ref_attn_map(noise_q, ref_k, ref_target_masks):
        # Inline of `audio_process/torch_utils.py:33`. No attn_bias / no
        # torch.cuda calls (the project's torch_gc() between iterations is
        # a memory hint, not math).
        ref_k = ref_k.to(noise_q.dtype).to(noise_q.device)
        scale = 1.0 / noise_q.shape[-1] ** 0.5
        noise_q = noise_q * scale
        noise_q = noise_q.transpose(1, 2)
        ref_k = ref_k.transpose(1, 2)
        attn = noise_q @ ref_k.transpose(-2, -1)
        x_ref_attn_map_source = attn.softmax(-1)

        x_ref_attn_maps = []
        ref_target_masks = ref_target_masks.to(noise_q.dtype)
        x_ref_attn_map_source = x_ref_attn_map_source.to(noise_q.dtype)
        for ref_target_mask in ref_target_masks:
            ref_target_mask = ref_target_mask[None, None, None, ...]
            x_ref_attn_map = x_ref_attn_map_source.clone()
            x_ref_attn_map = x_ref_attn_map * ref_target_mask
            x_ref_attn_map = x_ref_attn_map.sum(-1) / ref_target_mask.sum()
            x_ref_attn_map = x_ref_attn_map.permute(0, 2, 1)
            x_ref_attn_map = x_ref_attn_map.mean(-1)
            x_ref_attn_maps.append(x_ref_attn_map)
        return torch.concat(x_ref_attn_maps, dim=0)

    def get_attn_map_with_target(noise_q, key, shape, ref_target_masks, split_num=2):
        # Inline of `audio_process/torch_utils.py:70` (cp_split_hw=[1,1]
        # branch only — multi-GPU CP is out of scope for the Rust port).
        N_t, N_h, N_w = shape
        x_seqlens = N_h * N_w
        ref_k = key[:, :x_seqlens]
        noise_q = noise_q.contiguous()
        _, seq_lens, heads, _ = noise_q.shape
        class_num, _ = ref_target_masks.shape
        x_ref_attn_maps = torch.zeros(
            class_num, seq_lens, device=noise_q.device, dtype=noise_q.dtype
        )
        split_chunk = heads // split_num
        for i in range(split_num):
            per = calculate_x_ref_attn_map(
                noise_q[:, :, i * split_chunk:(i + 1) * split_chunk, :],
                ref_k[:, :, i * split_chunk:(i + 1) * split_chunk, :],
                ref_target_masks,
            )
            x_ref_attn_maps += per
        return x_ref_attn_maps / split_num

    cases = [
        # (B, num_heads, S_noise, head_dim, N_t, N_h, N_w, class_num)
        # mainstream case: 2 humans, small dims.
        (1, 4, 6, 8, 3, 2, 2, 2),
        # singleton batch, 8 heads (split into 2 chunks of 4).
        (1, 8, 12, 16, 4, 3, 3, 2),
        # 3-class case (one mask per human + a background class).
        (1, 4, 8, 8, 3, 2, 4, 3),
    ]
    for b, h, s_noise, d, n_t, n_h, n_w, class_num in cases:
        _set_seed(b * 10000 + h * 1000 + s_noise * 100 + d * 10 + class_num)
        s_per_frame = n_h * n_w
        s_full = n_t * s_per_frame
        # Inputs: noise_q in (B, S_noise, H, D); key in (B, S_full, H, D).
        # Both are POST-RoPE in the avatar attention call site; for fixture
        # parity the math is agnostic to RoPE — we just need matching
        # tensors on both sides.
        noise_q = torch.randn(b, s_noise, h, d, dtype=torch.float32)
        key = torch.randn(b, s_full, h, d, dtype=torch.float32)
        # Masks: binary {0, 1} of shape (class_num, s_per_frame). Make at
        # least one nonzero entry per class so the mask-sum normalization
        # doesn't divide by zero.
        masks = (torch.rand(class_num, s_per_frame) > 0.4).to(torch.float32)
        for c in range(class_num):
            if masks[c].sum() == 0:
                masks[c, 0] = 1.0
        out = get_attn_map_with_target(noise_q, key, (n_t, n_h, n_w), masks)
        _save(
            f"get_attn_map_with_target/b{b}_h{h}_sn{s_noise}_d{d}_t{n_t}_y{n_h}_x{n_w}_c{class_num}",
            {
                "in_noise_q": noise_q,
                "in_key": key,
                "in_masks": masks,
                "out_y": out.float(),
                "meta_s_per_frame": _i64(s_per_frame),
                "meta_class_num": _i64(class_num),
            },
        )


def extract_avatar_rope_1d():
    from longcat_video.modules.avatar.rope_3d import RotaryPositionalEmbedding1D

    print("[avatar_rope_1d]")
    # Cover the head_dims SingleStreamAttention will actually see in the
    # avatar checkpoint (hidden_size=4096, num_heads=32 → head_dim=128) plus
    # a smaller case for cheap sanity-checking.
    cases = [
        # (head_dim, B, n_heads, seq_len)
        (32, 1, 2, 6),
        (64, 2, 4, 10),
        (128, 1, 8, 8),
    ]
    for head_dim, b, n_heads, seq in cases:
        _set_seed(head_dim * 1000 + b * 100 + n_heads * 10 + seq)
        rope = RotaryPositionalEmbedding1D(head_dim=head_dim)
        x = torch.randn(b, n_heads, seq, head_dim, dtype=torch.float32)
        # Use floating-point positions to match the use-site
        # (normalized_pos / per_frame can be fractional in multitalk).
        pos = torch.randn(seq, dtype=torch.float32) * 5.0
        y = rope(x, pos)
        _save(
            f"avatar_rope_1d/forward_d{head_dim}_b{b}_h{n_heads}_s{seq}",
            {
                "in_x": x,
                "in_pos": pos,
                "out_y": y.float(),
                "meta_head_dim": _i64(head_dim),
            },
        )


def extract_text_encoder_relbias():
    from transformers.models.umt5.configuration_umt5 import UMT5Config
    from transformers.models.umt5.modeling_umt5 import UMT5Attention

    print("[text_encoder_relbias]")

    # Cover several (q_len, k_len, num_buckets, max_distance, n_heads)
    # combinations. The LongCat config uses the UMT5 defaults
    # (num_buckets=32, max_distance=128). num_heads varies by checkpoint
    # size; pick a couple to exercise the embedding-table shape.
    cases = [
        # (q_len, k_len, num_buckets, max_distance, n_heads, seed)
        (8, 8, 32, 128, 6, 100),
        (16, 24, 32, 128, 8, 101),
        (32, 32, 64, 256, 4, 102),
        (1, 8, 32, 128, 2, 103),
    ]
    for q_len, k_len, num_buckets, max_distance, n_heads, seed in cases:
        _set_seed(seed)
        cfg = UMT5Config(
            d_model=n_heads * 8,
            d_kv=8,
            num_heads=n_heads,
            d_ff=32,
            num_layers=1,
            relative_attention_num_buckets=num_buckets,
            relative_attention_max_distance=max_distance,
            dropout_rate=0.0,
            is_decoder=False,
        )
        attn = UMT5Attention(cfg, has_relative_attention_bias=True, layer_idx=0)
        attn.eval()

        # 1) Bucket map.
        # Reproduce the bucket computation _relative_position_bucket
        # does internally so we can fixture it. Same construction as
        # UMT5Attention.compute_bias.
        context_position = torch.arange(q_len, dtype=torch.long)[:, None]
        memory_position = torch.arange(k_len, dtype=torch.long)[None, :]
        relative_position = memory_position - context_position
        bucket_idx = attn._relative_position_bucket(relative_position)  # (q,k)

        # 2) Full bias: (1, n_heads, q_len, k_len)
        with torch.no_grad():
            bias = attn.compute_bias(q_len, k_len)
        weights = attn.relative_attention_bias.weight.detach().contiguous()

        tag = f"q{q_len}_k{k_len}_b{num_buckets}_d{max_distance}_h{n_heads}"
        _save(
            f"text_encoder_relbias/{tag}",
            {
                "out_buckets": bucket_idx.to(torch.int64).contiguous(),
                "out_bias": bias.float().contiguous(),
                "weight.relative_attention_bias.weight": weights.float(),
                "meta_q_len": _i64(q_len),
                "meta_k_len": _i64(k_len),
                "meta_num_buckets": _i64(num_buckets),
                "meta_max_distance": _i64(max_distance),
                "meta_n_heads": _i64(n_heads),
            },
        )


def extract_pipeline_t2v_loop():
    """End-to-end t2v inner loop with CFG-Zero + sign negation, matching
    the Python `generate_t2v` denoising body verbatim. Uses a tiny DiT
    and our (already-ported) scheduler so the fixture stays cheap.

    Note: pipeline_longcat_video.py:587 reshapes `st_star.view(B, 1, 1, 1)`
    (4D) and broadcasts against a 5D noise tensor. That works for B=1 by
    luck but raises a broadcast error for B>1. We reshape to (B,1,1,1,1)
    here to express the mathematical intent (per-batch scalar broadcast
    over the C/T/H/W tail); the Rust port does the same. So the b=2
    fixture is a guard against subtly-wrong CFG-Zero broadcasts on
    multi-batch inputs."""
    _patch_attention_for_dense()
    from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel
    from longcat_video.modules.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    print("[pipeline_t2v_loop]")

    cfg = dict(
        in_channels=4, out_channels=4, hidden_size=64, depth=2,
        num_heads=4, caption_channels=32, mlp_ratio=4, adaln_tembed_dim=32,
        frequency_embedding_size=64, patch_size=(1, 2, 2),
        cp_split_hw=(1, 1), text_tokens_zero_pad=False,
    )

    def _run_case(b: int, tag: str, seed: int):
        _set_seed(seed)
        model = LongCatVideoTransformer3DModel(**cfg).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(torch.randn_like(p) * 0.02)

        sch = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000, shift=7.0, use_dynamic_shifting=False,
            invert_sigmas=False, time_shift_type="linear",
        )
        n_steps = 3
        sch.set_timesteps(n_steps)

        t_in, h_in, w_in, m = 2, 8, 8, 6
        latents = torch.randn(b, cfg["in_channels"], t_in, h_in, w_in, dtype=torch.float32)
        enc_cond = torch.randn(b, 1, m, cfg["caption_channels"], dtype=torch.float32)
        enc_uncond = torch.zeros_like(enc_cond)
        prompt_embeds = torch.cat([enc_uncond, enc_cond], dim=0)  # (2B, 1, M, d)
        guidance_scale = 4.0

        trajectory = [latents.clone()]
        with torch.no_grad():
            for t in sch.timesteps:
                latent_input = torch.cat([latents] * 2, dim=0)
                t_batch = t.unsqueeze(0).expand(latent_input.shape[0]).contiguous()
                noise_pred = model(latent_input, t_batch, prompt_embeds)

                noise_uncond, noise_cond = noise_pred.chunk(2)
                # CFG-Zero scale
                B = noise_cond.shape[0]
                positive = noise_cond.reshape(B, -1)
                negative = noise_uncond.reshape(B, -1)
                dot = (positive * negative).sum(dim=1, keepdim=True)
                sq = (negative ** 2).sum(dim=1, keepdim=True) + 1e-8
                st_star = (dot / sq).view(B, 1, 1, 1, 1)
                mixed = noise_uncond * st_star + guidance_scale * (
                    noise_cond - noise_uncond * st_star
                )
                neg = -mixed
                latents = sch.step(neg, t, latents, return_dict=False)[0]
                trajectory.append(latents.clone())

        traj = torch.stack(trajectory, dim=0)
        tensors = _save_state_dict("model", model, {
            "in_initial_latents": trajectory[0].clone(),
            "in_prompt_embeds_cat": prompt_embeds.contiguous(),
            "out_trajectory": traj.float(),
            "meta_cfg": _i64(
                cfg["in_channels"], cfg["out_channels"],
                cfg["hidden_size"], cfg["depth"],
                cfg["num_heads"], cfg["caption_channels"],
                cfg["mlp_ratio"], cfg["adaln_tembed_dim"],
                cfg["frequency_embedding_size"],
                cfg["patch_size"][0], cfg["patch_size"][1], cfg["patch_size"][2],
            ),
            "meta_n_steps": _i64(n_steps),
            "meta_guidance_scale_x100": _i64(int(guidance_scale * 100)),
        })
        _save(f"pipeline_t2v_loop/{tag}", tensors)

    _run_case(b=1, tag="cfg_zero_tiny", seed=8888)
    _run_case(b=2, tag="cfg_zero_b2", seed=9001)


def extract_pipeline_helpers():
    """Pure helpers from pipeline_longcat_video.py:
      - optimized_scale (CFG-Zero per-batch scalar)
      - get_timesteps_sigmas(use_distill=False) (linspace)"""
    import importlib
    print("[pipeline_helpers]")

    # optimized_scale parity (5D latent shape like the real pipeline).
    cases = [
        # (B, C, T, H, W, seed)
        (1, 4, 2, 8, 8, 700),
        (2, 4, 2, 8, 8, 701),
        (3, 16, 3, 4, 4, 702),
    ]
    for b, c, t, h, w, seed in cases:
        _set_seed(seed)
        pos = torch.randn(b, c, t, h, w, dtype=torch.float32)
        neg = torch.randn(b, c, t, h, w, dtype=torch.float32)
        # Reproduce the upstream calc directly to avoid pulling the whole
        # pipeline module (it has heavy diffusers deps).
        pos_flat = pos.reshape(b, -1)
        neg_flat = neg.reshape(b, -1)
        dot = (pos_flat * neg_flat).sum(dim=1)
        sq = (neg_flat ** 2).sum(dim=1) + 1e-8
        st_star = dot / sq  # (B,)
        _save(
            f"pipeline_helpers/optimized_scale_b{b}_c{c}_t{t}_h{h}_w{w}",
            {
                "in_positive": pos.contiguous(),
                "in_negative": neg.contiguous(),
                "out_st_star": st_star.float().contiguous(),
                "meta_b": _i64(b),
            },
        )

    # t2v_sigmas_linspace parity: use_distill=False is just
    # torch.linspace(1, 0.001, steps).
    for steps in [1, 4, 50]:
        sigmas = torch.linspace(1.0, 0.001, steps).to(torch.float32)
        _save(
            f"pipeline_helpers/t2v_sigmas_n{steps}",
            {
                "out_sigmas": sigmas.contiguous(),
                "meta_steps": _i64(steps),
            },
        )


def extract_vae_blend():
    """Numerical parity for `blend_v` / `blend_h` (the spatial-tile
    blend helpers used in `tiled_encode` / `tiled_decode`). Pure-Python
    reference — no VAE weights needed.

    The Python ops are in-place; this extractor reproduces them on a
    fresh tensor so the saved `out_*` is the result after blending.
    """
    print("[vae_blend]")
    cases = [
        # (B, C, T, H, W, blend_extent, seed, axis)
        (1, 4, 2, 8, 8, 3, 900, "v"),
        (1, 4, 2, 8, 8, 3, 901, "h"),
        (2, 6, 3, 12, 16, 4, 902, "v"),
        (2, 6, 3, 12, 16, 4, 903, "h"),
        # Edge: blend_extent equals dim — full overlap, ramp covers whole tile.
        (1, 2, 1, 4, 4, 4, 904, "v"),
        # Edge: blend_extent larger than dim — Python clamps via min().
        (1, 2, 1, 4, 4, 8, 905, "h"),
    ]
    for b, c, t, h, w, be, seed, axis in cases:
        _set_seed(seed)
        a = torch.randn(b, c, t, h, w, dtype=torch.float32)
        bt = torch.randn(b, c, t, h, w, dtype=torch.float32)
        out = bt.clone()
        if axis == "v":
            be_eff = min(a.shape[-2], out.shape[-2], be)
            for y in range(be_eff):
                out[:, :, :, y, :] = (
                    a[:, :, :, -be_eff + y, :] * (1 - y / be_eff)
                    + out[:, :, :, y, :] * (y / be_eff)
                )
        else:  # "h"
            be_eff = min(a.shape[-1], out.shape[-1], be)
            for x in range(be_eff):
                out[:, :, :, :, x] = (
                    a[:, :, :, :, -be_eff + x] * (1 - x / be_eff)
                    + out[:, :, :, :, x] * (x / be_eff)
                )
        _save(
            f"vae_blend/{axis}_b{b}_c{c}_t{t}_h{h}_w{w}_be{be}",
            {
                "in_a": a.contiguous(),
                "in_b": bt.contiguous(),
                "out_blended": out.contiguous(),
                "meta_blend_extent": _i64(be),
            },
        )


def extract_tokenizer():
    """UMT5 tokenizer parity. Loads the real LongCat tokenizer.json (the
    same file the Rust `Umt5Tokenizer` will load) via the Python
    `tokenizers` library directly — same crate, same algorithm — so the
    fixture is true apples-to-apples with our Rust wrapper.

    Saves (input_ids, attention_mask) tensors per (prompts × max_len)
    combination. Prompt strings live in a sibling .txt file (one per
    line, in batch order); safetensors can only hold tensors.

    Source: tmp/longcat_tokenizer/tokenizer.json
      curl -L -o tmp/longcat_tokenizer/tokenizer.json \\
        https://huggingface.co/meituan-longcat/LongCat-Video/resolve/main/tokenizer/tokenizer.json
    """
    from tokenizers import Tokenizer

    print("[tokenizer]")

    tok_path = PROJECT_ROOT / "tmp" / "longcat_tokenizer" / "tokenizer.json"
    if not tok_path.is_file():
        print(f"  skipping: {tok_path.relative_to(PROJECT_ROOT)} not present")
        return

    # Mirror prompt_clean before tokenizing — the Rust path does the same.
    import html
    import re
    def _clean(s: str) -> str:
        s = html.unescape(html.unescape(s))
        s = s.strip()
        s = re.sub(r"\s+", " ", s)
        return s.strip()

    prompts = [
        "A cat sitting on a windowsill.",
        "The quick brown fox jumps over the lazy dog.",
        "  Excess   whitespace\tand\nnewlines  ",
        "HTML entities like &amp; and &#39; should unescape.",
        # Long, will exercise truncation at smaller max_len.
        " ".join(["a"] * 200),
    ]

    out_dir = FIXTURES / "tokenizer"
    out_dir.mkdir(parents=True, exist_ok=True)
    # JSON list — round-trips strings containing newlines/tabs unambiguously,
    # which "\n".join cannot.
    import json
    (out_dir / "prompts.json").write_text(
        json.dumps(prompts, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for max_len in [16, 64, 512]:
        tok = Tokenizer.from_file(str(tok_path))
        from tokenizers import processors  # noqa: F401 (load side-effect)
        tok.enable_truncation(max_length=max_len)
        tok.enable_padding(
            length=max_len,
            pad_id=tok.padding["pad_id"] if tok.padding else 0,
            pad_token=tok.padding["pad_token"] if tok.padding else "<pad>",
            direction="right",
        )
        cleaned = [_clean(p) for p in prompts]
        encodings = tok.encode_batch(cleaned, add_special_tokens=True)
        batch = len(encodings)
        # Sanity: every row is exactly max_len after pad+truncate.
        for enc in encodings:
            assert len(enc.ids) == max_len, (len(enc.ids), max_len)
            assert len(enc.attention_mask) == max_len

        input_ids = torch.tensor([enc.ids for enc in encodings], dtype=torch.int64)
        attention_mask = torch.tensor(
            [enc.attention_mask for enc in encodings], dtype=torch.int64
        )
        _save(
            f"tokenizer/L{max_len}",
            {
                "out_input_ids": input_ids.contiguous(),
                "out_attention_mask": attention_mask.contiguous(),
                "meta_batch": _i64(batch),
                "meta_max_len": _i64(max_len),
            },
        )


def extract_text_encoder_stack():
    """End-to-end UMT5 encoder: embed_tokens + N blocks + final_layer_norm.

    Generates a couple of tiny configs (small vocab, 2 layers) so the
    fixture stays cheap; the LongCat checkpoint will reuse the exact same
    state-dict topology, just larger.
    """
    from transformers.models.umt5.configuration_umt5 import UMT5Config
    from transformers.models.umt5.modeling_umt5 import UMT5EncoderModel

    print("[text_encoder_stack]")
    cases = [
        # (B, T, vocab, d_model, n_heads, d_kv, d_ff, num_layers, seed, mask?)
        (1, 6, 100, 32, 4, 8, 64, 2, 600, False),
        (2, 10, 200, 48, 4, 8, 96, 3, 601, True),
    ]
    for b, t, vocab, d_model, n_heads, d_kv, d_ff, num_layers, seed, use_mask in cases:
        _set_seed(seed)
        cfg = UMT5Config(
            vocab_size=vocab,
            d_model=d_model,
            d_kv=d_kv,
            num_heads=n_heads,
            d_ff=d_ff,
            num_layers=num_layers,
            relative_attention_num_buckets=32,
            relative_attention_max_distance=128,
            dropout_rate=0.0,
            is_decoder=False,
            tie_word_embeddings=True,
        )
        model = UMT5EncoderModel(cfg)
        model.eval()
        # Randomize layer-norm weights (default = ones) to exercise the
        # affine multiplication; HF's _init_weights also re-seeds them.
        with torch.no_grad():
            for block_i in model.encoder.block:
                block_i.layer[0].layer_norm.weight.copy_(
                    torch.randn_like(block_i.layer[0].layer_norm.weight)
                )
                block_i.layer[-1].layer_norm.weight.copy_(
                    torch.randn_like(block_i.layer[-1].layer_norm.weight)
                )
            model.encoder.final_layer_norm.weight.copy_(
                torch.randn_like(model.encoder.final_layer_norm.weight)
            )

        input_ids = torch.randint(0, vocab, (b, t), dtype=torch.long)
        if use_mask:
            mask = torch.ones(b, t, dtype=torch.long)
            mask[:, t // 2 :] = 0  # back-half padding on every row
        else:
            mask = None

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=mask)
        last_hidden = out.last_hidden_state

        tensors = {
            "in_input_ids": input_ids.to(torch.int64).contiguous(),
            "out_last_hidden": last_hidden.float().contiguous(),
            "meta_b": _i64(b),
            "meta_t": _i64(t),
            "meta_vocab": _i64(vocab),
            "meta_d_model": _i64(d_model),
            "meta_n_heads": _i64(n_heads),
            "meta_d_kv": _i64(d_kv),
            "meta_d_ff": _i64(d_ff),
            "meta_num_layers": _i64(num_layers),
        }
        if use_mask:
            tensors["in_attn_mask"] = mask.to(torch.int64).contiguous()

        # Encoder state-dict — pull from model.encoder so the keys match
        # the rooted-at-encoder VarBuilder in Rust.
        for k, p in model.encoder.state_dict().items():
            tensors[f"weight.{k}"] = p.detach().float().contiguous()

        tag = f"b{b}_t{t}_v{vocab}_d{d_model}_l{num_layers}{'_m' if use_mask else ''}"
        _save(f"text_encoder_stack/{tag}", tensors)


def extract_text_encoder_block():
    """Single UMT5Block (encoder, is_decoder=False) with full
    has_relative_attention_bias=True attention + gated-GELU FF."""
    from transformers.models.umt5.configuration_umt5 import UMT5Config
    from transformers.models.umt5.modeling_umt5 import UMT5Block

    print("[text_encoder_block]")
    cases = [
        # (B, T, d_model, n_heads, d_kv, d_ff, num_buckets, max_distance, seed, mask?)
        (1, 8, 32, 4, 8, 64, 32, 128, 500, False),
        (2, 12, 48, 6, 8, 128, 32, 128, 501, True),
        (1, 16, 64, 8, 8, 256, 32, 128, 502, True),
    ]
    for b, t, d_model, n_heads, d_kv, d_ff, num_buckets, max_distance, seed, use_mask in cases:
        _set_seed(seed)
        cfg = UMT5Config(
            d_model=d_model,
            d_kv=d_kv,
            num_heads=n_heads,
            d_ff=d_ff,
            num_layers=1,
            relative_attention_num_buckets=num_buckets,
            relative_attention_max_distance=max_distance,
            dropout_rate=0.0,
            is_decoder=False,
        )
        block = UMT5Block(cfg, layer_idx=0)
        block.eval()
        # Randomize layer-norm weights (default = ones) so the affine path
        # is exercised.
        with torch.no_grad():
            for ln_path in (
                block.layer[0].layer_norm,
                block.layer[-1].layer_norm,
            ):
                ln_path.weight.copy_(torch.randn_like(ln_path.weight))

        hidden = torch.randn(b, t, d_model, dtype=torch.float32)
        if use_mask:
            pad_mask = torch.ones(b, t, dtype=torch.float32)
            pad_mask[:, t // 2 :] = 0.0
            additive = (1.0 - pad_mask)[:, None, None, :] * torch.finfo(torch.float32).min
        else:
            additive = None

        with torch.no_grad():
            (out,) = block(hidden, attention_mask=additive)

        tensors = {
            "in_hidden": hidden.contiguous(),
            "out_hidden": out.float().contiguous(),
            # layer.0 = LayerSelfAttention
            "weight.layer.0.layer_norm.weight": block.layer[0]
            .layer_norm.weight.detach()
            .float()
            .contiguous(),
            "weight.layer.0.SelfAttention.q.weight": block.layer[0]
            .SelfAttention.q.weight.detach()
            .float()
            .contiguous(),
            "weight.layer.0.SelfAttention.k.weight": block.layer[0]
            .SelfAttention.k.weight.detach()
            .float()
            .contiguous(),
            "weight.layer.0.SelfAttention.v.weight": block.layer[0]
            .SelfAttention.v.weight.detach()
            .float()
            .contiguous(),
            "weight.layer.0.SelfAttention.o.weight": block.layer[0]
            .SelfAttention.o.weight.detach()
            .float()
            .contiguous(),
            "weight.layer.0.SelfAttention.relative_attention_bias.weight": block.layer[0]
            .SelfAttention.relative_attention_bias.weight.detach()
            .float()
            .contiguous(),
            # layer.1 = LayerFF
            "weight.layer.1.layer_norm.weight": block.layer[-1]
            .layer_norm.weight.detach()
            .float()
            .contiguous(),
            "weight.layer.1.DenseReluDense.wi_0.weight": block.layer[-1]
            .DenseReluDense.wi_0.weight.detach()
            .float()
            .contiguous(),
            "weight.layer.1.DenseReluDense.wi_1.weight": block.layer[-1]
            .DenseReluDense.wi_1.weight.detach()
            .float()
            .contiguous(),
            "weight.layer.1.DenseReluDense.wo.weight": block.layer[-1]
            .DenseReluDense.wo.weight.detach()
            .float()
            .contiguous(),
            "meta_b": _i64(b),
            "meta_t": _i64(t),
            "meta_d_model": _i64(d_model),
            "meta_n_heads": _i64(n_heads),
            "meta_d_kv": _i64(d_kv),
            "meta_d_ff": _i64(d_ff),
            "meta_num_buckets": _i64(num_buckets),
            "meta_max_distance": _i64(max_distance),
        }
        if use_mask:
            tensors["in_attn_mask"] = additive.float().contiguous()

        tag = f"b{b}_t{t}_d{d_model}_h{n_heads}_kv{d_kv}_ff{d_ff}{'_m' if use_mask else ''}"
        _save(f"text_encoder_block/{tag}", tensors)


def extract_text_encoder_layer_norm():
    from transformers.models.umt5.modeling_umt5 import UMT5LayerNorm

    print("[text_encoder_layer_norm]")
    cases = [
        # (B, T, d_model, seed)
        (1, 4, 16, 300),
        (2, 8, 64, 301),
    ]
    for b, t, d, seed in cases:
        _set_seed(seed)
        ln = UMT5LayerNorm(d, eps=1e-6)
        # Randomize the weight so we exercise the affine multiply.
        with torch.no_grad():
            ln.weight.copy_(torch.randn_like(ln.weight))
        x = torch.randn(b, t, d, dtype=torch.float32)
        with torch.no_grad():
            y = ln(x)
        _save(
            f"text_encoder_layer_norm/b{b}_t{t}_d{d}",
            {
                "in_x": x.contiguous(),
                "out_y": y.float().contiguous(),
                "weight.weight": ln.weight.detach().float().contiguous(),
                "meta_d": _i64(d),
            },
        )


def extract_text_encoder_layer_ff():
    from transformers.models.umt5.configuration_umt5 import UMT5Config
    from transformers.models.umt5.modeling_umt5 import UMT5LayerFF

    print("[text_encoder_layer_ff]")
    cases = [
        # (B, T, d_model, d_ff, seed)
        (1, 4, 16, 64, 400),
        (2, 8, 32, 128, 401),
        (1, 6, 64, 256, 402),
    ]
    for b, t, d_model, d_ff, seed in cases:
        _set_seed(seed)
        cfg = UMT5Config(
            d_model=d_model,
            d_ff=d_ff,
            d_kv=8,
            num_heads=2,
            num_layers=1,
            dropout_rate=0.0,
            is_decoder=False,
            feed_forward_proj="gated-gelu",
        )
        ff = UMT5LayerFF(cfg)
        ff.eval()
        # Randomize layer_norm.weight (default is ones), to exercise the affine.
        with torch.no_grad():
            ff.layer_norm.weight.copy_(torch.randn_like(ff.layer_norm.weight))
        x = torch.randn(b, t, d_model, dtype=torch.float32)
        with torch.no_grad():
            y = ff(x)
        tensors = {
            "in_x": x.contiguous(),
            "out_y": y.float().contiguous(),
            "weight.layer_norm.weight": ff.layer_norm.weight.detach().float().contiguous(),
            "weight.DenseReluDense.wi_0.weight": ff.DenseReluDense.wi_0.weight.detach()
            .float()
            .contiguous(),
            "weight.DenseReluDense.wi_1.weight": ff.DenseReluDense.wi_1.weight.detach()
            .float()
            .contiguous(),
            "weight.DenseReluDense.wo.weight": ff.DenseReluDense.wo.weight.detach()
            .float()
            .contiguous(),
            "meta_d_model": _i64(d_model),
            "meta_d_ff": _i64(d_ff),
        }
        _save(f"text_encoder_layer_ff/b{b}_t{t}_d{d_model}_ff{d_ff}", tensors)


def extract_text_encoder_self_attention():
    from transformers.models.umt5.configuration_umt5 import UMT5Config
    from transformers.models.umt5.modeling_umt5 import UMT5Attention

    print("[text_encoder_self_attention]")

    # Cover small + mid configs. The LongCat checkpoint uses UMT5-XXL
    # (d_model=4096, num_heads=64, d_kv=64). We stick to tiny configs
    # for fixture speed but keep the relative-bias plumbing identical.
    cases = [
        # (B, T, d_model, n_heads, d_kv, num_buckets, max_distance, seed, mask?)
        (1, 8, 32, 4, 8, 32, 128, 200, False),
        (2, 6, 24, 3, 8, 32, 128, 201, True),
        (1, 12, 64, 8, 8, 32, 128, 202, True),
    ]
    for b, t, d_model, n_heads, d_kv, num_buckets, max_distance, seed, use_mask in cases:
        _set_seed(seed)
        cfg = UMT5Config(
            d_model=d_model,
            d_kv=d_kv,
            num_heads=n_heads,
            d_ff=d_model * 2,
            num_layers=1,
            relative_attention_num_buckets=num_buckets,
            relative_attention_max_distance=max_distance,
            dropout_rate=0.0,
            is_decoder=False,
        )
        attn = UMT5Attention(cfg, has_relative_attention_bias=True, layer_idx=0)
        attn.eval()

        hidden = torch.randn(b, t, d_model, dtype=torch.float32)
        if use_mask:
            # Padding mask: 1 for keep, 0 for pad. Then Python builds:
            #   (1 - mask)[:, None, None, :] * float_min
            # We pass that additive form directly through Rust, so it's
            # what we save.
            pad_mask = torch.ones(b, t, dtype=torch.float32)
            pad_mask[:, t // 2 :] = 0.0  # mask the back half of every row
            additive = (1.0 - pad_mask)[:, None, None, :] * torch.finfo(torch.float32).min
        else:
            additive = None

        with torch.no_grad():
            out, _ = attn(hidden, attention_mask=additive)

        tensors = {
            "in_hidden": hidden.contiguous(),
            "out_attn": out.float().contiguous(),
            "weight.q.weight": attn.q.weight.detach().float().contiguous(),
            "weight.k.weight": attn.k.weight.detach().float().contiguous(),
            "weight.v.weight": attn.v.weight.detach().float().contiguous(),
            "weight.o.weight": attn.o.weight.detach().float().contiguous(),
            "weight.relative_attention_bias.weight": attn.relative_attention_bias.weight.detach()
            .float()
            .contiguous(),
            "meta_b": _i64(b),
            "meta_t": _i64(t),
            "meta_d_model": _i64(d_model),
            "meta_n_heads": _i64(n_heads),
            "meta_d_kv": _i64(d_kv),
            "meta_num_buckets": _i64(num_buckets),
            "meta_max_distance": _i64(max_distance),
        }
        if use_mask:
            tensors["in_attn_mask"] = additive.float().contiguous()

        tag = f"b{b}_t{t}_d{d_model}_h{n_heads}_kv{d_kv}{'_m' if use_mask else ''}"
        _save(f"text_encoder_self_attention/{tag}", tensors)


def extract_whisper_encoder():
    """HF WhisperEncoder forward with `output_hidden_states=True`.

    Whisper-Large v3 ships with 32 encoder layers / d_model=1280 /
    n_mels=128. We extract a *tiny* version (4 layers, d=64, n_mels=16)
    so the fixture stays cheap, then validate the architecture matches
    by porting weights through Rust's `WhisperEncoder` and checking
    per-layer parity against the HF reference.

    Whisper-large parity is verified later via the full-checkpoint
    smoke test (no fixture; load real weights and round-trip the
    layer_norm output through Python and Rust). The tiny fixture's job
    is to lock down the *architecture* — conv stem, learned-positional
    add, pre-norm attention block, gelu_erf FFN.
    """
    from transformers import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    print("[whisper_encoder]")
    # (B, n_mels, T_mel, d_model, encoder_layers, encoder_attention_heads,
    #  encoder_ffn_dim, max_source_positions, seed)
    cases = [
        # Tiny smoke: 4 layers, d=64, n_mels=16, T_mel=48 (→ T_enc=24 after stride-2).
        # HF asserts T_mel == 2 * max_source_positions, so the two are paired.
        (1, 16, 48, 64, 4, 4, 128, 24, 700),
        # Slightly larger: B=2, d=96, 6 layers — exercises batching.
        (2, 16, 64, 96, 6, 4, 192, 32, 701),
    ]
    for b, n_mels, t_mel, d_model, e_layers, e_heads, e_ffn, max_pos, seed in cases:
        _set_seed(seed)
        # `vocab_size` and pad/bos/eos must be set to avoid HF's stub-config
        # assertions; the encoder doesn't actually use them, but the parent
        # WhisperConfig is shared with the decoder.
        cfg = WhisperConfig(
            d_model=d_model,
            encoder_layers=e_layers,
            encoder_attention_heads=e_heads,
            decoder_layers=1,
            decoder_attention_heads=e_heads,
            encoder_ffn_dim=e_ffn,
            decoder_ffn_dim=e_ffn,
            num_mel_bins=n_mels,
            max_source_positions=max_pos,
            max_target_positions=16,
            vocab_size=128,
            pad_token_id=0,
            bos_token_id=0,
            eos_token_id=0,
            decoder_start_token_id=1,
            activation_function="gelu",
        )
        model = WhisperEncoder(cfg)
        model.eval()
        # Randomize the conv biases and layer-norm weights so they aren't all
        # near zero/one (catches affine-multiplication bugs).
        with torch.no_grad():
            model.conv1.bias.copy_(torch.randn_like(model.conv1.bias) * 0.1)
            model.conv2.bias.copy_(torch.randn_like(model.conv2.bias) * 0.1)
            for layer in model.layers:
                layer.self_attn_layer_norm.weight.copy_(
                    torch.randn_like(layer.self_attn_layer_norm.weight) * 0.3 + 1.0
                )
                layer.self_attn_layer_norm.bias.copy_(
                    torch.randn_like(layer.self_attn_layer_norm.bias) * 0.1
                )
                layer.final_layer_norm.weight.copy_(
                    torch.randn_like(layer.final_layer_norm.weight) * 0.3 + 1.0
                )
                layer.final_layer_norm.bias.copy_(
                    torch.randn_like(layer.final_layer_norm.bias) * 0.1
                )
            model.layer_norm.weight.copy_(
                torch.randn_like(model.layer_norm.weight) * 0.3 + 1.0
            )
            model.layer_norm.bias.copy_(torch.randn_like(model.layer_norm.bias) * 0.1)

        input_features = torch.randn(b, n_mels, t_mel)

        with torch.no_grad():
            out = model(
                input_features,
                output_hidden_states=True,
                return_dict=True,
            )
        last_hidden = out.last_hidden_state
        hiddens = out.hidden_states  # tuple of length e_layers + 1

        assert len(hiddens) == e_layers + 1, (
            f"expected {e_layers + 1} hiddens, got {len(hiddens)}"
        )

        tensors = {
            "in_input_features": input_features.float().contiguous(),
            # `.clone()` so the safetensors writer doesn't reject this as
            # sharing storage with hiddens[e_layers] (HF returns the same
            # tensor twice when output_hidden_states is set).
            "out_last_hidden": last_hidden.detach().float().clone().contiguous(),
            "meta_b": _i64(b),
            "meta_n_mels": _i64(n_mels),
            "meta_t_mel": _i64(t_mel),
            "meta_d_model": _i64(d_model),
            "meta_encoder_layers": _i64(e_layers),
            "meta_encoder_attention_heads": _i64(e_heads),
            "meta_encoder_ffn_dim": _i64(e_ffn),
            "meta_max_source_positions": _i64(max_pos),
        }
        for i, h in enumerate(hiddens):
            tensors[f"out_hidden_{i}"] = h.detach().float().clone().contiguous()
        for k, p in model.state_dict().items():
            tensors[f"weight.{k}"] = p.detach().float().contiguous()

        tag = f"b{b}_m{n_mels}_t{t_mel}_d{d_model}_l{e_layers}_h{e_heads}"
        _save(f"whisper_encoder/{tag}", tensors)


def extract_whisper_audio_emb():
    """Layer-bucket + interpolate fixture.

    Fakes a 33-state hidden stack (matches Whisper-v3's 32 layers + final
    layer_norm), applies the exact pipeline_longcat_video_avatar.py
    extraction (bucket means of [0:8], [8:16], [16:24], [24:32], plus the
    raw [32]), and linear-interpolates from ENC_FPS=50 to fps=25, then
    stacks to (B, T_video, 5, d). The 33 stack lets Rust verify the
    bucketing without depending on Whisper itself.
    """
    import torch.nn.functional as F

    print("[whisper_audio_emb]")
    # (B, T_enc, d, video_length, seed). The truncate-to-`video_length*2`
    # rule is hard-coded in the upstream Whisper-v3 path; no `target_fps`
    # knob (codex review).
    cases = [
        (1, 100, 16, 50, 800),
        (2, 80, 24, 40, 801),
    ]
    for b, t_enc, d, video_length, seed in cases:
        _set_seed(seed)
        # 33 hiddens, each (B, T_enc, d).
        hiddens = [torch.randn(b, t_enc, d) for _ in range(33)]

        # Layer-bucket: means of [0:8],[8:16],[16:24],[24:32], raw[32].
        with torch.no_grad():
            feats = []
            feats.append(torch.stack(hiddens[0:8], dim=2).mean(dim=2))   # (B, T_enc, d)
            feats.append(torch.stack(hiddens[8:16], dim=2).mean(dim=2))
            feats.append(torch.stack(hiddens[16:24], dim=2).mean(dim=2))
            feats.append(torch.stack(hiddens[24:32], dim=2).mean(dim=2))
            feats.append(hiddens[32])

            # Upstream `pipeline_longcat_video_avatar.py:603` hard-codes
            # `audio_prompts[:, :video_length * 2]` for the Whisper path.
            truncate_to = min(video_length * 2, t_enc)

            resampled = []
            for f in feats:
                trimmed = f[:, :truncate_to, :]  # (B, t_keep, d)
                # F.interpolate wants (B, C, L) with mode='linear', so reshape
                # to put d as channel and t as length. The avatar pipeline
                # calls this with align_corners=True (see
                # `pipeline_longcat_video_avatar.py:568`).
                bc = trimmed.permute(0, 2, 1).contiguous()  # (B, d, t_keep)
                interp = F.interpolate(
                    bc, size=video_length, mode="linear", align_corners=True
                )
                interp = interp.permute(0, 2, 1).contiguous()  # (B, T_video, d)
                resampled.append(interp)
            audio_emb = torch.stack(resampled, dim=2)  # (B, T_video, 5, d)

        tensors = {
            "out_audio_emb": audio_emb.float().contiguous(),
            "meta_b": _i64(b),
            "meta_t_enc": _i64(t_enc),
            "meta_d": _i64(d),
            "meta_video_length": _i64(video_length),
        }
        for i, h in enumerate(hiddens):
            tensors[f"in_hidden_{i}"] = h.float().contiguous()

        tag = f"b{b}_te{t_enc}_d{d}_v{video_length}"
        _save(f"whisper_audio_emb/{tag}", tensors)


def extract_whisper_audio_window():
    """Avatar audio-windowing fixture, mirroring run_demo_avatar_*.py:215-221.

    Given `full_audio_emb` of shape `(T_full, 5, D)` (layer_bucket_and_
    interpolate output, already squeezed), produces the `(1, num_frames,
    5, 5, D)` tensor passed as `audio_embs` to the avatar DiT.
    """
    print("[whisper_audio_window]")
    # (T_full, D, num_frames, audio_stride, batch, seed)
    # batch is the leading B dim added to full_audio_emb; the demo path
    # uses B=1 (input is 3-D, output is 4-D after the [None,...]).
    # Multi-batch cases exercise the rank-4 path the Rust helper accepts.
    cases = [
        # 25 fps with stride=1: window cleanly inside T_full.
        (60, 16, 25, 1, 1, 900),
        # Boundary case: num_frames * audio_stride > T_full, clamping kicks in.
        (40, 24, 25, 2, 1, 901),
        # B=2 batched audio sources (e.g., num_videos_per_prompt > 1).
        (60, 16, 12, 1, 2, 902),
    ]
    for t_full, d, num_frames, audio_stride, b, seed in cases:
        _set_seed(seed)
        if b == 1:
            full_audio_emb = torch.randn(t_full, 5, d)
        else:
            full_audio_emb = torch.randn(b, t_full, 5, d)

        # Mirror the demo script *exactly* for the B=1 path; for the
        # batched path apply the same windowing per row and stack.
        indices = torch.arange(2 * 2 + 1) - 2
        audio_start_idx = 0
        audio_end_idx = audio_start_idx + audio_stride * num_frames
        center_indices = (
            torch.arange(audio_start_idx, audio_end_idx, audio_stride).unsqueeze(1)
            + indices.unsqueeze(0)
        )
        center_indices = torch.clamp(center_indices, min=0, max=t_full - 1)
        if b == 1:
            audio_emb = full_audio_emb[center_indices][None, ...]
        else:
            rows = [full_audio_emb[bi][center_indices] for bi in range(b)]
            audio_emb = torch.stack(rows, dim=0)

        tensors = {
            "in_full_audio_emb": full_audio_emb.float().contiguous(),
            "out_audio_emb": audio_emb.float().contiguous(),
            "meta_t_full": _i64(t_full),
            "meta_d": _i64(d),
            "meta_num_frames": _i64(num_frames),
            "meta_audio_stride": _i64(audio_stride),
            "meta_batch": _i64(b),
        }
        tag = f"b{b}_tf{t_full}_d{d}_nf{num_frames}_st{audio_stride}"
        _save(f"whisper_audio_window/{tag}", tensors)


def extract_whisper_mel():
    """Whisper feature extractor parity fixture.

    Two pieces:
      1. mel_filter_bank: exercises the Slaney-style filterbank
         constructor (no audio, just shapes/values vs HF).
      2. end-to-end wav -> (1, 128, 3000) log-mel via HF's
         WhisperFeatureExtractor — exercises the full STFT + log clamp +
         normalize chain.
    """
    import numpy as np
    from transformers import WhisperFeatureExtractor
    from transformers.audio_utils import mel_filter_bank

    print("[whisper_mel]")
    # 1. Standalone mel filterbank (n_fft=400, n_mels=128, sr=16000).
    fb = mel_filter_bank(
        num_frequency_bins=201,
        num_mel_filters=128,
        min_frequency=0.0,
        max_frequency=8000.0,
        sampling_rate=16000,
        norm="slaney",
        mel_scale="slaney",
    )
    tensors = {
        "out_mel_filters": torch.from_numpy(fb).float().contiguous(),
        "meta_num_frequency_bins": _i64(201),
        "meta_n_mels": _i64(128),
        "meta_min_frequency": _i64(0),
        "meta_max_frequency": _i64(8000),
        "meta_sampling_rate": _i64(16000),
    }
    _save("whisper_mel/filter_bank_slaney_201_128_0_8000_16000", tensors)

    # 2. End-to-end on a short waveform (1 second). The HF pipeline
    #    pads to 30s internally so the output is still (1, 128, 3000).
    fe = WhisperFeatureExtractor(
        feature_size=128, n_fft=400, hop_length=160,
        chunk_length=30, sampling_rate=16000,
    )
    rng = np.random.default_rng(7000)
    wav = rng.standard_normal(16000).astype(np.float32)
    feats = fe(wav, sampling_rate=16000, return_tensors="np").input_features
    assert feats.shape == (1, 128, 3000)
    tensors = {
        "in_wav": torch.from_numpy(wav).float().contiguous(),
        "out_features": torch.from_numpy(feats).float().contiguous(),
        "meta_n_mels": _i64(128),
        "meta_n_samples": _i64(16000),
        "meta_n_frames": _i64(3000),
    }
    _save("whisper_mel/extract_wav1s_seed7000", tensors)

    # 3. Same as (2) but a 5-second waveform — exercises a longer
    #    span before the pad.
    rng = np.random.default_rng(7001)
    wav = rng.standard_normal(16000 * 5).astype(np.float32)
    feats = fe(wav, sampling_rate=16000, return_tensors="np").input_features
    tensors = {
        "in_wav": torch.from_numpy(wav).float().contiguous(),
        "out_features": torch.from_numpy(feats).float().contiguous(),
        "meta_n_mels": _i64(128),
        "meta_n_samples": _i64(16000 * 5),
        "meta_n_frames": _i64(3000),
    }
    _save("whisper_mel/extract_wav5s_seed7001", tensors)


def extract_loudness_norm():
    """ITU-R BS.1770-4 integrated loudness + the avatar pipeline's
    `_loudness_norm` (skip-if-|L|>100, else scale to -23 LUFS).

    Reference: pyloudnorm.Meter(rate, filter_class='K-weighting',
    block_size=0.4, overlap=0.75) + pyloudnorm.normalize.loudness.
    """
    import numpy as np
    import pyloudnorm as pyln

    print("[loudness_norm]")
    # (duration_s, seed) — picks a few typical-length mono clips.
    cases = [
        (2, 9000),
        (5, 9001),
        (10, 9002),
    ]
    rate = 16000
    target_lufs = -23.0
    for duration_s, seed in cases:
        rng = np.random.default_rng(seed)
        # Speech-like white noise (the integrated_loudness output isn't
        # very sensitive to spectral content — what matters is the
        # gating + K-weighting).
        wav = (rng.standard_normal(rate * duration_s) * 0.1).astype(np.float32)

        meter = pyln.Meter(rate, filter_class="K-weighting", block_size=0.4, overlap=0.75)
        loudness = float(meter.integrated_loudness(wav.astype(np.float64)))
        if abs(loudness) > 100:
            normed = wav
        else:
            normed = pyln.normalize.loudness(wav.astype(np.float64), loudness, target_lufs)
            normed = normed.astype(np.float32)

        tensors = {
            "in_wav": torch.from_numpy(wav).float().contiguous(),
            "out_loudness": torch.tensor([loudness], dtype=torch.float64).contiguous(),
            "out_normalized": torch.from_numpy(normed).float().contiguous(),
            "meta_rate": _i64(rate),
            "meta_duration_s": _i64(duration_s),
            "meta_target_lufs_x1000": _i64(int(target_lufs * 1000)),
        }
        tag = f"d{duration_s}s_seed{seed}"
        _save(f"loudness_norm/{tag}", tensors)


LAYERS = {
    "rope_3d": extract_rope_3d,
    "scheduler": extract_scheduler,
    "blocks": extract_blocks,
    "attention": extract_attention,
    "dit_block": extract_dit_block,
    "dit": extract_dit,
    "pipeline_loop": extract_pipeline_loop,
    "pipeline_cfg": extract_pipeline_cfg,
    "conv3d": extract_conv3d,
    "vae_primitives": extract_vae_primitives,
    "vae_blocks": extract_vae_blocks,
    "vae_structural": extract_vae_structural,
    "vae_pipeline": extract_vae_encoder_decoder,
    "autoencoder": extract_autoencoder,
    "avatar_rope_1d": extract_avatar_rope_1d,
    "get_attn_map_with_target": extract_get_attn_map_with_target,
    "avatar_attention": extract_avatar_attention,
    "avatar_audio_proj": extract_avatar_audio_proj,
    "avatar_single_stream_attn": extract_avatar_single_stream_attn,
    "avatar_dit_block": extract_avatar_dit_block,
    "avatar_dit": extract_avatar_dit,
    "avatar_dit_full": extract_avatar_dit_full,
    "diagonal_gaussian": extract_diagonal_gaussian,
    "text_encoder_relbias": extract_text_encoder_relbias,
    "text_encoder_self_attention": extract_text_encoder_self_attention,
    "text_encoder_layer_norm": extract_text_encoder_layer_norm,
    "text_encoder_layer_ff": extract_text_encoder_layer_ff,
    "text_encoder_block": extract_text_encoder_block,
    "text_encoder_stack": extract_text_encoder_stack,
    "pipeline_helpers": extract_pipeline_helpers,
    "pipeline_t2v_loop": extract_pipeline_t2v_loop,
    "tokenizer": extract_tokenizer,
    "vae_blend": extract_vae_blend,
    "whisper_encoder": extract_whisper_encoder,
    "whisper_audio_emb": extract_whisper_audio_emb,
    "whisper_audio_window": extract_whisper_audio_window,
    "whisper_mel": extract_whisper_mel,
    "loudness_norm": extract_loudness_norm,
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
