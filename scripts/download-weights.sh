#!/usr/bin/env bash
#
# Download the model weights needed by caaaat-rs from Hugging Face.
#
# Pulls only the directories/files we actually use (skips e.g. whisper's
# flax/fp32 shards we don't read, the project-page assets dir, etc.) by
# combining `GIT_LFS_SKIP_SMUDGE=1 git clone` with explicit
# `git lfs pull --include=...`.
#
# Re-running is safe: existing clones are re-used (git pull instead of
# re-clone), missing LFS files are fetched, present ones are skipped.
#
# Usage:
#   scripts/download-weights.sh                   # default: full base_model
#   scripts/download-weights.sh --int8            # also pull base_model_int8/
#   scripts/download-weights.sh --int8-only       # skip base_model/, pull only base_model_int8/
#   scripts/download-weights.sh --no-int8         # explicit: only base_model/ (default)
#   scripts/download-weights.sh --target-dir DIR  # default: tmp/
#
# Total disk:
#   * base_model/ + text_encoder/ + whisper/ + vae/ + lora/ ≈ 80 GB
#   * --int8-only (replaces base_model/ with base_model_int8/) ≈ 65 GB
#   * --int8 (both) ≈ 95 GB
#
# Bandwidth roughly equals disk (LFS smudges into the working tree, no
# git pack to decompress on top).
#
# Prerequisites:
#   * git (any modern version).
#   * git-lfs (the script will tell you how to install if missing).
#   * Enough disk for the choice above.
#   * Internet bandwidth — the full pull is ~80 GB. Expect 30-90 minutes
#     on a typical residential link.

set -euo pipefail

# ---- defaults -----------------------------------------------------------

TARGET_DIR="${TARGET_DIR:-tmp}"
WANT_INT8=0          # also pull base_model_int8/ (default: off)
WANT_F32_BASE=1      # pull base_model/ (default: on)

# ---- argv parsing -------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        --int8)        WANT_INT8=1 ;;
        --no-int8)     WANT_INT8=0 ;;
        --int8-only)   WANT_INT8=1; WANT_F32_BASE=0 ;;
        --target-dir)  shift; TARGET_DIR="$1" ;;
        --help|-h)
            sed -n '3,/^set -euo pipefail/p' "$0" | sed -e 's/^# \{0,1\}//' -e '/^set -euo pipefail/d'
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            echo "run with --help for usage." >&2
            exit 2
            ;;
    esac
    shift
done

# ---- prerequisite checks ------------------------------------------------

if ! command -v git >/dev/null 2>&1; then
    echo "error: git is required but not on PATH." >&2
    exit 1
fi

if ! command -v git-lfs >/dev/null 2>&1; then
    cat >&2 <<'EOF'
error: git-lfs is required but not on PATH.

Install:
  Ubuntu/Debian:  sudo apt install git-lfs
  Fedora/RHEL:    sudo dnf install git-lfs
  macOS (brew):   brew install git-lfs
  Other:          https://git-lfs.com/

Then run: git lfs install
EOF
    exit 1
fi

# Per-user one-time init (idempotent — git lfs install is safe to re-run).
git lfs install --skip-repo >/dev/null

mkdir -p "$TARGET_DIR"

# ---- helpers ------------------------------------------------------------

# clone_or_pull <hf_repo> <local_dir>
#   First pass: `GIT_LFS_SKIP_SMUDGE=1 git clone <hf_repo> <local_dir>` so
#   the clone finishes quickly with LFS pointer files only.
#   Subsequent passes: `git -C <local_dir> pull` to update the small text
#   files; LFS contents are fetched explicitly below by `lfs_pull`.
clone_or_pull() {
    local repo="$1"
    local dir="$2"

    if [[ -d "$dir/.git" ]]; then
        echo "==> updating existing $dir"
        GIT_LFS_SKIP_SMUDGE=1 git -C "$dir" pull --ff-only
    else
        echo "==> cloning $repo into $dir (LFS smudge skipped — fast)"
        GIT_LFS_SKIP_SMUDGE=1 git clone "$repo" "$dir"
        git -C "$dir" lfs install --local >/dev/null
    fi
}

# lfs_pull <local_dir> <include_globs_comma_separated> <exclude_globs_comma_separated>
#   Materialize only the listed glob patterns from LFS. Patterns are
#   git-lfs style globs relative to the repo root, comma-separated. Pass an
#   empty string to skip a list.
lfs_pull() {
    local dir="$1"
    local include="$2"
    local exclude="${3:-}"
    local args=()
    if [[ -n "$include" ]]; then args+=(--include="$include"); fi
    if [[ -n "$exclude" ]]; then args+=(--exclude="$exclude"); fi
    echo "==> pulling LFS contents into $dir"
    echo "    include: ${include:-<none>}"
    [[ -n "$exclude" ]] && echo "    exclude: $exclude"
    git -C "$dir" lfs pull "${args[@]}"
}

# verify_files <local_dir> <relative_path...>
#   Print a clear error and exit if any of the listed files is missing or
#   is still an LFS pointer (= a few hundred bytes of text starting with
#   `version https://git-lfs.github.com/spec/`).
verify_files() {
    local dir="$1"
    shift
    local missing=0
    for rel in "$@"; do
        local full="$dir/$rel"
        if [[ ! -f "$full" ]]; then
            echo "error: missing $full" >&2
            missing=1
            continue
        fi
        if head -c 200 "$full" 2>/dev/null | grep -q "^version https://git-lfs.github.com"; then
            echo "error: $full is still an LFS pointer (LFS pull missed this file)" >&2
            missing=1
        fi
    done
    if [[ "$missing" -ne 0 ]]; then
        exit 1
    fi
}

# ---- base LongCat-Video (UMT5 text encoder + VAE + tokenizer) -----------

BASE_DIR="$TARGET_DIR/LongCat-Video-weights"
BASE_REPO="https://huggingface.co/meituan-longcat/LongCat-Video"

# We need: tokenizer/ (~21 MB), text_encoder/ (~22 GB), vae/ (~485 MB).
# We do NOT need: dit/, scheduler/, model_index.json's referenced extras.
BASE_INCLUDE="tokenizer/**,text_encoder/**,vae/**"

clone_or_pull "$BASE_REPO" "$BASE_DIR"
lfs_pull "$BASE_DIR" "$BASE_INCLUDE" ""
verify_files "$BASE_DIR" \
    "tokenizer/tokenizer.json" \
    "text_encoder/model-00001-of-00005.safetensors" \
    "vae/diffusion_pytorch_model.safetensors"

# ---- LongCat-Video-Avatar-1.5 ------------------------------------------

AVATAR_DIR="$TARGET_DIR/LongCat-Video-Avatar-1.5"
AVATAR_REPO="https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.5"

# Always pull: lora/ + Whisper's single model.safetensors (skip the
# flax/fp32 variants we don't read).
AVATAR_INCLUDES=(
    "lora/**"
    "whisper-large-v3/model.safetensors"
    "whisper-large-v3/*.json"
    "whisper-large-v3/*.txt"
)

# Optional: base_model/ (full bf16, ~30 GB)
if [[ "$WANT_F32_BASE" -eq 1 ]]; then
    AVATAR_INCLUDES+=("base_model/**")
fi

# Optional: base_model_int8/ (~15 GB) — composes with --use-distill via
# `cargo run ... --int8` at inference time.
if [[ "$WANT_INT8" -eq 1 ]]; then
    AVATAR_INCLUDES+=("base_model_int8/**")
fi

# Explicit excludes (defense in depth — sparse skipping the whisper flax
# variants is also handled by the positive include list above, but a
# matched-against include can still get pulled if its leading path is
# referenced by another include pattern).
AVATAR_EXCLUDES=(
    "assets/**"
    "vocal_separator/**"
    "scheduler/**"
    "whisper-large-v3/flax_model.msgpack"
    "whisper-large-v3/model.fp32-*.safetensors"
)

# Join arrays into the comma-separated globs git-lfs wants.
IFS=, AVATAR_INCLUDE_STR="${AVATAR_INCLUDES[*]}"
IFS=, AVATAR_EXCLUDE_STR="${AVATAR_EXCLUDES[*]}"
unset IFS

clone_or_pull "$AVATAR_REPO" "$AVATAR_DIR"
lfs_pull "$AVATAR_DIR" "$AVATAR_INCLUDE_STR" "$AVATAR_EXCLUDE_STR"

# Verification depends on which variants we asked for.
VERIFY_FILES=(
    "lora/dmd_lora.safetensors"
    "whisper-large-v3/model.safetensors"
)
if [[ "$WANT_F32_BASE" -eq 1 ]]; then
    VERIFY_FILES+=("base_model/diffusion_pytorch_model-00001-of-00006.safetensors")
fi
if [[ "$WANT_INT8" -eq 1 ]]; then
    # Avatar v1.5 INT8 shards live under `base_model_int8/` with a
    # different file prefix from the bf16 base_model/: they're named
    # `quantized_model-XXXXX-of-XXXXX.safetensors`. Verify the first shard.
    VERIFY_FILES+=("base_model_int8/quantized_model-00001-of-00004.safetensors")
fi

verify_files "$AVATAR_DIR" "${VERIFY_FILES[@]}"

# ---- summary ------------------------------------------------------------

echo
echo "Done. Weights are at:"
echo "  $BASE_DIR"
echo "  $AVATAR_DIR"
echo
echo "Disk usage:"
du -sh "$BASE_DIR" "$AVATAR_DIR" 2>/dev/null || true
echo
echo "Next: build and run the demo —"
echo "  cargo build --release --features cuda --bin run_avatar_at2v"
echo "  cargo run   --release --features cuda --bin run_avatar_at2v -- --help"
