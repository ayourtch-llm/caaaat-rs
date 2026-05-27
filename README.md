# caaaat-rs

A Rust port of [LongCat-Video](https://huggingface.co/meituan-longcat/LongCat-Video) and
[LongCat-Video-Avatar-1.5](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.5)
inference, built on [`candle`](https://github.com/huggingface/candle). The goal is
methodical, fixture-tested numerical parity with the upstream Python pipeline for
single-GPU inference — text-to-video, audio-driven text-to-video, audio + image-to-video,
and audio-driven long-video continuation.

> **Status.** Algorithmic parity for inference on a single GPU is complete:
> singletalk + multitalk avatar, long-video KV-cache, INT8 quantization with
> LoRA composition, distill schedule, and three-call multitalk CFG. Out of
> scope: flash-attn / block-sparse / xformers fast kernels (candle uses dense
> SDPA — math-equivalent, just slower) and Ulysses multi-GPU context-parallel.
> See [Scope cuts](#scope-cuts-vs-upstream) below.

## Table of contents

- [Hardware and software prerequisites](#hardware-and-software-prerequisites)
- [Quick start](#quick-start)
  - [1. Clone the repo and install Rust](#1-clone-the-repo-and-install-rust)
  - [2. Download the model weights](#2-download-the-model-weights)
  - [3. Build](#3-build)
  - [4. Generate a video](#4-generate-a-video)
- [CLI: `run_avatar_at2v`](#cli-run_avatar_at2v)
  - [Long-video generation](#long-video-generation)
  - [INT8 quantization](#int8-quantization)
  - [Distillation LoRA (`--use-distill`)](#distillation-lora---use-distill)
  - [Multitalk-mode CFG (`--ref-target-masks`)](#multitalk-mode-cfg---ref-target-masks)
- [Output: PNG frames → MP4](#output-png-frames--mp4)
- [Tests](#tests)
- [Fixture extraction (for parity tests)](#fixture-extraction-for-parity-tests)
- [Project layout](#project-layout)
- [Scope cuts vs upstream](#scope-cuts-vs-upstream)
- [License](#license)

## Hardware and software prerequisites

| Component | Requirement |
|---|---|
| Rust toolchain | 1.82+ (`rustup install stable`). Edition 2024 is enabled in `Cargo.toml`. |
| GPU (recommended) | CUDA-capable Linux box with **≥ 40 GB VRAM** (80 GB for INT8+LoRA composition). Tested on H100 / Grace-Hopper-class hardware. |
| CPU | Works for unit tests and tiny shapes; full-resolution inference is impractically slow without a GPU. |
| Apple Silicon | Metal backend builds (`--features metal`) compile, but isn't covered by the demo binary. |
| Disk | ~80 GB for the full weight set (text encoder, VAE, avatar DiT, Whisper-Large-v3, DMD LoRA). The `scripts/download-weights.sh --int8-only` mode trims this to ~65 GB by replacing the bf16 avatar DiT with its INT8-quantized variant. Plus working space for output frames. |
| Python (only for tests) | 3.10+ via `uv` or `venv`. Needed only to (a) extract fixtures used by the parity tests and (b) cross-check things against upstream. **The demo runtime does NOT need Python.** |

## Quick start

### 1. Clone the repo and install Rust

```bash
git clone <this repo URL>
cd caaaat-rs

# Rust toolchain (skip if you already have rustup ≥ 1.82):
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

### 2. Download the model weights

The demo binary expects two checkpoint trees under `tmp/`. None are bundled
in the repo. Use the helper script:

```bash
# Default: pulls everything needed for full-precision inference (~80 GB).
scripts/download-weights.sh

# To also pull the INT8-quantized DiT (~+15 GB; composes with --use-distill):
scripts/download-weights.sh --int8

# To use ONLY the INT8 DiT and skip the full-precision base_model/ (~65 GB total):
scripts/download-weights.sh --int8-only

# To target a different directory than tmp/:
scripts/download-weights.sh --target-dir /mnt/big-disk/weights
```

The script:
* Checks for `git` + `git-lfs`, with install hints if either is missing.
* Clones with `GIT_LFS_SKIP_SMUDGE=1` so the initial clone is fast, then
  selectively fetches only the LFS files we actually read (skips Whisper's
  flax variants and fp32 shards, the project-page `assets/`, the
  `vocal_separator/` checkpoint, etc.). Saves ~25 GB vs a full clone.
* Is **idempotent** — re-run anytime to update or retry a partial download.
* Verifies the expected files materialized (catches "still an LFS pointer"
  failures explicitly).

If you'd rather pull manually, the equivalent commands are:

```bash
mkdir -p tmp && cd tmp
git lfs install

GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/meituan-longcat/LongCat-Video LongCat-Video-weights
cd LongCat-Video-weights
git lfs pull --include="tokenizer/**,text_encoder/**,vae/**"
cd ..

GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.5
cd LongCat-Video-Avatar-1.5
git lfs pull \
  --include="base_model/**,lora/**,whisper-large-v3/model.safetensors,whisper-large-v3/*.json,whisper-large-v3/*.txt" \
  --exclude="assets/**,vocal_separator/**,whisper-large-v3/flax_model.msgpack,whisper-large-v3/model.fp32-*.safetensors"
cd ../..
```

After the downloads finish you should have:

```
tmp/LongCat-Video-weights/
├── tokenizer/tokenizer.json
├── text_encoder/model-0000{1..5}-of-00005.safetensors  (UMT5-xxl, ~22 GB)
├── vae/diffusion_pytorch_model.safetensors             (~485 MB)
└── ...

tmp/LongCat-Video-Avatar-1.5/
├── base_model/        diffusion_pytorch_model-0000{1..6}-of-00006.safetensors  (~30 GB bf16)
├── base_model_int8/   quantized_model-0000{1..4}-of-00004.safetensors          (~15 GB; --int8 only)
├── lora/dmd_lora.safetensors                                                   (~2.4 GB)
└── whisper-large-v3/model.safetensors                                          (~3 GB)
```

You can override any of these paths via CLI flags
(`--weights-dir`, `--avatar-dir`, `--whisper-path`).

### 3. Build

```bash
# CUDA (recommended; release builds with full optimization):
cargo build --release --features cuda --bin run_avatar_at2v

# CPU-only (for unit tests / dev):
cargo build --bin run_avatar_at2v
```

Other available features: `metal` (Apple Silicon), `mkl` (Intel MKL), `accelerate` (macOS Accelerate).

### 4. Generate a video

You need a **mono 16 kHz WAV** file. If you have a multi-channel or different
sample-rate file, convert with ffmpeg:

```bash
ffmpeg -i speech.wav -ac 1 -ar 16000 tmp/speech_16k.wav
```

Then run a short demo:

```bash
cargo run --release --features cuda --bin run_avatar_at2v -- \
  --prompt 'A cat in a tuxedo telling a joke at a podium' \
  --wav tmp/speech_16k.wav \
  --output-dir tmp/cat_demo \
  --height 320 --width 480 --num-frames 33 --steps 8 \
  --device cuda --use-distill --use-kv-cache
```

This produces 33 PNG frames in `tmp/cat_demo/` (~1.4 s of video @ 24 fps). On
an 80 GB CUDA box the first segment takes ~4 min including weight load (the
weight load is one-shot; subsequent segments are cached).

## CLI: `run_avatar_at2v`

All flags via `cargo run --release --features cuda --bin run_avatar_at2v -- --help`.
Key knobs:

| Flag | Meaning |
|---|---|
| `--prompt <STR>` | Text prompt (required). |
| `--wav <PATH>` | 16 kHz mono WAV (required). |
| `--negative-prompt <STR>` | Defaults to `"bad quality, blurry, low resolution, watermark, distorted"`. |
| `--output-dir <DIR>` | Where to write PNG frames. |
| `--height <N>` / `--width <N>` | Output resolution. Must satisfy `H % 32 == 0`, `W % 32 == 0`. |
| `--num-frames <N>` | Video frames per segment. Constraint: `(N - 1) % 4 == 0`. Defaults to 33 (= 1.4 s @ 24 fps). |
| `--steps <N>` | Denoising steps. With `--use-distill` use 8. |
| `--text-cfg <F>` / `--audio-cfg <F>` | CFG scales. With `--use-distill` set to 1.0 (auto-applied). |
| `--device cpu | cuda` | Default `cpu`. Use `cuda` for any real work. |
| `--use-distill` | Avatar-v1.5 8-step DMD2 schedule. Also auto-loads `<avatar_dir>/../lora/dmd_lora.safetensors`. |
| `--no-lora` | Disable LoRA loading (even under `--use-distill`). |
| `--lora-path <FILE>` | Explicit LoRA file path. |
| `--lora-multiplier <F>` | LoRA delta scale (default 1.0; matches Python). |
| `--int8` | Load `base_model_int8/` instead of `base_model/`. Composes with `--use-distill` / `--lora-path` — LoRA is merged on top of the INT8 dequant. |
| `--num-segments <N>` | Chained AVC segments (default 1; > 1 enables long-video). |
| `--num-cond-frames <K>` | Overlap between segments (default 13). |
| `--use-kv-cache` / `--no-kv-cache` | Use the per-block KV-cache fast path. Default is on (matches upstream). |
| `--ref-target-masks <FILE>` | Enable multitalk-mode CFG on AVC segments. See below. |
| `--weights-dir <DIR>` / `--avatar-dir <DIR>` / `--whisper-path <FILE>` | Override checkpoint paths. |

### Long-video generation

The demo first generates one segment via `at2v`, then chains AVC ("audio-driven
video continuation") segments using the trailing `--num-cond-frames` of the
prior output as conditioning. Total output length is
`num_frames + (num_segments - 1) × (num_frames - num_cond_frames)`.

```bash
# ~30 second video (33 frames × 36 segments, 13-frame overlap) at 320×480:
cargo run --release --features cuda --bin run_avatar_at2v -- \
  --prompt 'A cat in a tuxedo telling a joke at a podium' \
  --wav tmp/speech_30s_16k.wav \
  --output-dir tmp/cat_30s \
  --height 320 --width 480 --num-frames 33 --num-cond-frames 13 --steps 8 \
  --num-segments 36 \
  --device cuda --use-distill --use-kv-cache
```

Inference on an 80 GB CUDA box: ~232 s for segment 0 + ~300 s per subsequent
segment cached ≈ 3 hours for the 30 s output above. Each segment writes to
`<output-dir>/segment_NNN/*.png`.

### INT8 quantization

Drop GPU memory pressure 4× by loading the INT8 checkpoint. The DiT dequantizes
on read (no kernel-level INT8 math), so inference precision is bf16 / f32 as
usual:

```bash
cargo run --release --features cuda --bin run_avatar_at2v -- \
  --prompt 'A cat in a tuxedo telling a joke at a podium' \
  --wav tmp/speech_16k.wav \
  --output-dir tmp/cat_int8 \
  --avatar-dir tmp/LongCat-Video-Avatar-1.5/base_model_int8 \
  --height 320 --width 480 --num-frames 13 --steps 8 \
  --device cuda --int8 --use-distill
```

### Distillation LoRA (`--use-distill`)

`--use-distill` switches the scheduler to the avatar-v1.5 8-step DMD2 sigmas,
forces `text_cfg = audio_cfg = 1.0`, disables `enhance_hf`, and auto-loads
the DMD LoRA from `<avatar_dir>/../lora/dmd_lora.safetensors`. With
`--no-lora` the schedule changes but no LoRA delta is applied.

Composing with `--int8`: the LoRA delta is merged on top of the INT8 dequant
in a single `VarBuilder` pass. The composed loader needs ~80 GB during the
LoRA build (transient F32 intermediates inside the merge math); fits on an
80 GB GPU but probably not on a 40 GB one.

### Multitalk-mode CFG (`--ref-target-masks`)

When more than one speaker appears in the source video, upstream's
multitalk path routes per-speaker audio via 1D RoPE on the audio cross-attn
keys. To enable it, write a `(human_num, H, W)` F32 tensor to a safetensors
file under the key `"ref_target_masks"`:

```python
# build_masks.py — quick mask authoring example
import torch, safetensors.torch as st
# 2 speakers, source resolution 480×640. Mask values > 0 indicate the
# pixels each speaker occupies in the reference frame.
masks = torch.zeros(2, 480, 640)
masks[0, :, :320] = 1.0   # speaker 0: left half
masks[1, :, 320:] = 1.0   # speaker 1: right half
st.save_file({"ref_target_masks": masks}, "refmasks.safetensors")
```

Then:

```bash
cargo run --release --features cuda --bin run_avatar_at2v -- \
  --prompt 'Two cats arguing at a podium' \
  --wav tmp/speech_16k.wav \
  --output-dir tmp/multitalk_demo \
  --height 480 --width 640 --num-frames 33 --num-cond-frames 13 --steps 8 \
  --num-segments 6 \
  --device cuda --use-distill --use-kv-cache \
  --ref-target-masks refmasks.safetensors
```

Multitalk only activates on AVC segments (segment 0 is `at2v` which has no
multitalk concept upstream). The CLI tiles the single `--wav` across
`human_num` speakers as a stopgap; a real multi-speaker setup would supply
distinct per-speaker audio.

## Output: PNG frames → MP4

The CLI writes one PNG per frame. To stitch them into a playable MP4:

```bash
ffmpeg -framerate 24 -i tmp/cat_demo/frame_%05d.png \
  -c:v libx264 -pix_fmt yuv420p -crf 18 tmp/cat_demo.mp4
```

To add the source audio:

```bash
ffmpeg -framerate 24 -i tmp/cat_demo/frame_%05d.png -i tmp/speech_16k.wav \
  -c:v libx264 -pix_fmt yuv420p -crf 18 -c:a aac -shortest tmp/cat_demo.mp4
```

## Tests

The project ships with a layered test suite:

```bash
# Fast subset (~10 s; skips tests that need the full real-weight checkpoints):
cargo test --tests --quiet -- \
  --skip whisper_real --skip smoke_load_whisper \
  --skip smoke_whisper_audio_emb_e2e \
  --skip smoke_load_all_real_weights \
  --skip smoke_avatar_at2v_1_step_real_weights \
  --skip smoke_int8_avatar_coverage

# All lib unit tests (~50; ~20 ms):
cargo test --lib --quiet

# Full suite including real-weight smoke tests (~4 min; needs the
# checkpoints under tmp/ and a CUDA device):
cargo test --release --features cuda --quiet
```

Fixture-driven parity tests (under `tests/`) require the fixtures in
`fixtures/` — extract them once via the Python helper below.

## Fixture extraction (for parity tests)

Several tests load Python-generated `(input, expected_output)` pairs and
assert numerical parity. Extract them by running the upstream Python
reference inside a `uv`/`venv`:

```bash
# One-shot setup (needs Python 3.12 because LongCat-Video pins newer torch):
python3 -m venv tmp/venv
tmp/venv/bin/pip install --upgrade pip
tmp/venv/bin/pip install -r python/requirements.txt   # if present
# Or: install torch + diffusers + safetensors + einops + transformers + librosa.

# Clone the upstream Python implementation as a sibling of the avatar repo:
git clone https://github.com/meituan-longcat/LongCat-Video tmp/LongCat-Video

# Extract one layer's fixtures (each layer is independent):
tmp/venv/bin/python python/extract_fixtures.py rope_3d
tmp/venv/bin/python python/extract_fixtures.py avatar_attention
tmp/venv/bin/python python/extract_fixtures.py get_attn_map_with_target

# Or extract everything at once:
tmp/venv/bin/python python/extract_fixtures.py all
```

Fixture files land under `fixtures/<layer>/<case>.safetensors`. The Rust
tests skip with a helpful hint if a fixture is missing, so partial
extraction is fine.

## Project layout

```
src/
├── modules/                        # Model layers (port of longcat_video/modules)
│   ├── attention.rs                # Self/cross attention + multitalk helpers
│   ├── blocks.rs                   # Patch embed, AdaLN, FFN, RMS/Layer norms
│   ├── conv3d.rs                   # Causal 3D conv used by the VAE
│   ├── dit.rs / dit_block.rs       # Base t2v DiT
│   ├── lora.rs                     # LoRA delta merge
│   ├── rope_3d.rs                  # 3D rotary positional embedding
│   ├── scheduler.rs                # Flow-matching Euler discrete scheduler
│   ├── text_encoder/               # UMT5-xxl
│   ├── vae/                        # WAN-style autoencoder (causal 3D)
│   ├── whisper/                    # Whisper-Large-v3 audio encoder
│   └── avatar/                     # Audio-driven DiT + 1D RoPE + audio_proj
│       ├── attention.rs            # SingleStreamAttention (audio cross-attn)
│       ├── blocks.rs               # AudioProjModel
│       ├── dit.rs / dit_block.rs   # Avatar DiT with audio + ref-frame branches
│       └── rope_3d.rs              # 1D rotary for multitalk
├── pipeline/
│   ├── text_to_video.rs            # Base t2v orchestrator
│   └── audio_to_video.rs           # at2v + ai2v + AVC orchestrator (incl. multitalk three-call CFG)
├── weights.rs / weights_overlay.rs # Sharded safetensors + INT8 dequant + LoRA overlay loaders
├── audio_preprocess.rs             # Whisper feature extraction + windowing
├── frame_writer.rs                 # PNG output
├── text_processing/                # Prompt clean + tokenizer wrapper
└── bin/run_avatar_at2v.rs          # Demo CLI

tests/                              # Fixture-driven parity tests (one per layer)
python/extract_fixtures.py          # Generates the fixtures from the upstream Python
fixtures/                           # Generated; gitignored
tmp/                                # Weights, demo outputs, working state; gitignored
```

## Scope cuts vs upstream

The Rust port aims for **algorithmic parity for single-GPU inference**. The
following code paths from the Python reference are intentionally not ported
and bail at runtime if anyone enables them:

| Feature | Why dropped | Workaround |
|---|---|---|
| Flash-attn 2 / 3, xformers fast attention | candle 0.10 has no flash op | Falls back to `scaled_dot_product_attention` (dense fp32-internal). Math-equivalent for the avatar checkpoint, just slower. |
| Block-sparse attention (BSA) | Custom Triton kernel; doesn't build under candle | The avatar-1.5 checkpoint ships with `enable_bsa=False`, so this never fires in normal generation. |
| Ulysses multi-GPU context-parallel (CP) | Multi-GPU collective communication is out of scope | `cp_split_hw = (1, 1)` only — single-GPU inference. |
| `audio_process/torch_utils.cache_video` / `save_video_ffmpeg` | These are post-processing helpers, not model code | Use `ffmpeg` directly (see [Output](#output-png-frames--mp4)). |

These are not parity gaps in the **algorithmic** sense — they're alternate
kernels and orchestrations for the same math.

## License

Licensed under either MIT or Apache 2.0 (your choice). Upstream LongCat-Video
weights and model code are MIT-licensed; respect their terms when
redistributing checkpoints.
