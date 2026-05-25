# Handover 7 — avc + frame writer + avatar mask plumbing

**Date:** 2026-05-26 (continuation of session 6).
**Branch:** `main` at commit `7b81137`.
**Previous handovers:** `tmp/handover1.md` through `tmp/handover6.md`.

## TL;DR for the fresh session

Session 7 closed three of the seven "what's still NOT done" items
from handover6 — the ones that didn't require the 30 GB
checkpoint download to validate:

1. **avc orchestrator** (`generate_avc_with_embeds`) — audio-driven
   video continuation, the same dual-CFG denoise as ai2v but with
   `num_cond_latents > 1` conditioning latents derived by VAE-
   encoding the trailing frames of a source video.
2. **PNG frame writer** (`src/frame_writer.rs`) — turns the
   `decode_video` output `(B, T, H, W, 3)` tensor into a sequence
   of PNG files; no ffmpeg needed for the final hand-off.
3. **Avatar DiT `encoder_attention_mask` plumbing** — the at2v /
   ai2v / avc orchestrators now thread the per-batch (B, M)
   attention masks through the dual-CFG forwards instead of
   bailing on Some(mask). The avatar DiT applies
   `text_tokens_zero_pad` exactly like the base DiT.

Total tests: **188 in the fast sweep** (was 181 — +7 new), all
green. The two slow Whisper real-weights smokes (skipped from the
fast sweep) still pass on demand.

## Session 7 commits (newest first)

```
7b81137 Codex follow-ups: avc divisibility + frame_writer comment
1dc4f4e Avatar DiT: thread encoder_attention_mask + text_tokens_zero_pad
1d16870 Add PNG frame writer
d6e9db0 Port avatar generate_avc orchestrator (video continuation)
```

## Codex review state

Two rounds of review during this session.

- **d6e9db0 / 1d16870 / 1dc4f4e (batched review)**:
  - #1 (avc divisibility check): real. The Rust port enforced
    `(num_cond_frames - 1) % vae_scale_temporal == 0` but Python
    uses integer division and doesn't require divisibility.
    Dropped the check; the existing `t_cond == num_cond_latents`
    validation after VAE encoding catches genuine mismatches.
    Fixed in 7b81137.
  - #2 (frame_writer comment): real. My comment claimed PIL-style
    behavior, but PIL's `astype(uint8)` truncates while my code
    rounds. The CODE was correct (matches diffusers'
    `numpy_to_pil` which does `(x*255).round().astype("uint8")`),
    but the COMMENT was wrong. Comment rewritten in 7b81137.
  - Avatar mask plumbing: clean. No silent mask drops; the
    `text_tokens_zero_pad` branch matches the base DiT.

- **7b81137 (ack only)**: codex confirmed both fixes addressed
  the load-bearing issues; no open items.

## What's done across all sessions (running totals)

| Component | Tests | Notes |
|---|---|---|
| Original LongCat DiT | 39 | full layer parity |
| VAE (Wan 2.1 + 2.2) | 35 | encode/decode + AutoencoderKLWan + gaussian + spatial tiling |
| Avatar variant DiT | 16 + **2** | t2v parity + NEW mask-equivalence tests |
| UMT5 text encoder | 17 | 5 layer-level + stack parity |
| Pipeline orchestration | 9 | denoise loops + helpers |
| Tokenizer | 11 | prompt_clean + tokenize_padded |
| Tokenizer real parity | 3 | Real `tokenizer.json` vs Python `tokenizers` lib |
| encode_prompt smoke | 5 | shapes/dtypes for solo / w/neg / NVP=3 tile / B=2 batch |
| LoRA delta-merge | 6 | 5 unit + 1 real DMD smoke |
| VAE blend helpers | 6 | blend_v + blend_h_overlap fixture parity |
| VAE tiling integration | 4 | dispatch + single-tile equivalence + multi-tile shape |
| bucket_config | 4 | lookup, aliasing, nearest-pick, demo-size invariant |
| Whisper encoder | 2 | 4-layer + 6-layer tiny parity vs HF |
| Whisper audio_emb | 2 | layer-bucket + interpolate vs `F.interpolate(align_corners=True)` |
| Whisper audio windowing | 3 | B=1 demo path + B=2 batched path |
| Whisper mel | 3 | Slaney filterbank (1e-6) + 1 s + 5 s wav parity (2e-4) |
| Whisper real weights smoke | 1 | 30 s zero-mel forward through real `model.safetensors` |
| Whisper e2e smoke | 1 | wav→mel→encoder→bucket→window against real Whisper-Large |
| Loudness norm | 3 | BS.1770 integrated_loudness + normalize vs pyloudnorm (1e-6) |
| Avatar denoise loop smoke | 2 + **1** | at2v + ai2v 3-step + **NEW avc num_cond_latents=2** |
| **NEW: PNG frame writer** | **4** | round-trip + batched naming + channel check + clamp |
| weights_smoke (avatar) | 2 | DiT structural load |
| **Total** | **190** | All green (188 fast + 2 slow Whisper smokes) |

## What's still NOT done

| # | What | Estimate | Why important |
|---|---|---|---|
| 1 | **Real VAE + UMT5 checkpoint smoke** | ~1 h after download | Confirms architecture parity at the real shipped scale; tokenize + encode a prompt, encode an image, run avatar DiT for 2 steps |
| 2 | **Demo CLI** (`bin/run_avatar_at2v.rs`) | 2-3 h | End-to-end Rust binary: prompt + wav + (optional) image → frames. PNG frame writer is now ready (item 3 below is done) |
| 3 | **mp4 frame writer (ffmpeg pipe)** | 1 h | PNG path landed in session 7. Add an mp4 mode that pipes raw RGB into ffmpeg for users with ffmpeg installed (avatar checkpoint includes lipsync audio so an mp4 with the original wav muxed in is the nicer artifact) |
| 4 | **Multitalk-mode CFG (ref_target_masks)** for ai2v | 4-6 h | Three-call CFG branch in upstream PLUS a new spatial-mask path through the avatar attention block (see `tmp/LongCat-Video/longcat_video/modules/avatar/attention.py:207-209` — needs `get_attn_map_with_target` and the spatial reweighting). Bigger than initially estimated |
| 5 | **quantization.py port** | 2 h | int8 quantized variant in `base_model_int8/` |
| 6 | **KV-cache in avatar DiT (and avc orchestrator's use_kv_cache=True path)** | 2-3 h | The Python avc default is `use_kv_cache=True`; the current Rust port supports only the `use_kv_cache=False` path. Performance-only on a single-GPU run, but the official demos use it |

(Removed from the handover6 list: ai2v ref_target_masks is folded
into multitalk CFG (#4) above. Attention mask plumbing in avatar
DiT — done. avc orchestrator — done. PNG frame writer — done.)

## Highest-leverage next item

Same as handover6: **real-weights end-to-end smoke** is the
single move that unlocks the demo CLI and validates the full pipe.
Download the LongCat-Video VAE + UMT5 (~30 GB from
`meituan-longcat/LongCat-Video` — only the `vae/` and
`text_encoder/` subdirs are needed; the avatar DiT itself is
already in `tmp/LongCat-Video-Avatar-1.5/base_model/`).

Once those land:
1. Add a `tests/avatar_real_weights_smoke.rs` (mirroring
   `tests/whisper_real_weights_smoke.rs`) that loads the real
   VAE + UMT5 via `VarBuilder::from_mmaped_safetensors` and runs
   2 inference steps end-to-end.
2. Land the demo CLI (`src/bin/run_avatar_at2v.rs`) once that
   smoke passes — `frame_writer` is wired and ready to consume
   the decoded output.

## Architecture decisions worth remembering

(Plus everything from handovers 1-6)

- **`generate_avc_with_embeds` delegates to `denoise_ai2v`**: avc
  is just ai2v with `num_cond_latents > 1`. The orchestrator
  VAE-encodes the trailing source-video frames into the
  conditioning latents and then calls the existing ai2v denoise
  loop — no separate inner loop needed.
- **`avc` divisibility check intentionally absent**: upstream
  Python's `prepare_latents` uses integer division (`num_cond_latents
  = 1 + (num_cond_frames - 1) // vae_scale_temporal`) and doesn't
  reject mis-divisible inputs. The Rust port leaves the
  arithmetic the same and validates against the actual VAE output
  count afterwards (`t_cond == num_cond_latents`).
- **PNG quantization is round-then-cast, not truncate**: matches
  diffusers' `VaeImageProcessor.numpy_to_pil` (`(x*255).round().
  astype("uint8")`), not raw PIL `astype(uint8)` truncation.
  Boundary value: f32 `0.5 → u8 128` (rounding) vs `127`
  (truncation). The diffusers behavior is what the LongCat-Video
  pipeline produces in practice.
- **Avatar DiT `text_tokens_zero_pad`**: defaults to `true` per
  the shipped config. When the encoder_attention_mask has any
  zeros, the masked positions in `encoder_hidden_states` are
  zeroed via fp32 broadcast-multiply before re-casting to the
  input dtype, matching the base DiT's exact code path. Validated
  by a load-bearing equivalence test:
  `forward(enc, mask=partial) == forward(enc * mask, mask=None)`.
- **Orchestrators reject mixed mask args**: passing
  `prompt_attention_mask=Some, negative_prompt_attention_mask=None`
  is an error (and vice-versa). The dual-CFG pair concatenates
  both into a `(2B, M)` tensor for the doubled DiT call, so they
  must either both exist or both be absent.

## How to resume

```bash
cd /home/ayourtch/ayourtch/rust/caaaat-rs

# Verify baseline (fast — skips the 6-min Whisper real-weights smokes):
cargo test --tests --quiet -- \
  --skip whisper_real --skip smoke_load_whisper \
  --skip smoke_whisper_audio_emb_e2e
# Expect: 188 tests, ~20 s including compile.

# Full sweep including the slow Whisper smokes (~12 min):
cargo test --tests --quiet

# Targeted smokes:
cargo test --test avatar_pipeline_loop -- --nocapture
cargo test --test avatar_dit_full -- --nocapture
cargo test --lib frame_writer -- --nocapture

# Codex review state at handover7:
#  - 7b81137 ack came back clean (no open items).
```

## Codex (pty-2) state at handover

All pending reviews returned and were addressed. Last codex
interaction is the ack of 7b81137 ("those fixes address the
load-bearing issues I saw").
