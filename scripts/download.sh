#!/bin/bash
# Fetch every external artifact this environment needs into data/downloads/.
#
# Estimated total download size: ~1.4 GB (plus ~0.46 GB transient if the public
# image bank has to be re-extracted)
#   - Rectified-flow CelebA-HQ 256 checkpoint (Liu et al., ICLR 2023), 1.05 GB,
#     Google Drive id 1ryhuJGz75S35GEdWDLiq4XFrsbwPdHnF (linked from
#     github.com/gnobitab/RectifiedFlow) -> data/downloads/rf_celebahq256/
#   - torchvision AlexNet ImageNet weights (LPIPS backbone), 233 MB, and
#     InceptionV3 ImageNet weights (FID features), 104 MB
#     -> data/downloads/torch_hub/checkpoints/
#   - Only if data/celebahq256/public_celebahq256.npz is missing: the CelebA-HQ
#     256 training shard huggingface.co/datasets/korexyz/celeba-hq-256x256
#     data/train-00000-of-00006.parquet, from which the 164 public calibration
#     and dev images are extracted (needs python with pyarrow + pillow).
# The held-out test images ship inside eval/test/ and are not fetched here.
# Idempotent: existing files with the right checksum are kept.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

sha_ok() { [ -f "$1" ] && [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ]; }

fetch_gdrive() {  # fetch_gdrive <file id> <output path>
  local id="$1" out="$2" page
  page="$(mktemp)"
  curl -sSL "https://drive.usercontent.google.com/download?id=${id}&export=download" -o "$page"
  if grep -q 'name="uuid"' "$page"; then
    local uuid
    uuid="$(grep -o 'name="uuid" value="[^"]*"' "$page" | sed 's/.*value="//;s/"$//')"
    curl -sSL -o "${out}.part" "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t&uuid=${uuid}"
    rm -f "$page"
  else
    mv "$page" "${out}.part"
  fi
  mv "${out}.part" "$out"
}

# 1. Flow prior: rectified flow trained on CelebA-HQ 256 (the paper's pixel-space prior).
RF_DIR=data/downloads/rf_celebahq256
RF_CKPT=$RF_DIR/checkpoint_10.pth
RF_SHA=890198b78860ca1eb679d01485231f6fcb47161a215aab4a94de7fd7156d6d00
mkdir -p "$RF_DIR"
if ! sha_ok "$RF_CKPT" "$RF_SHA"; then
  echo "[download] rectified-flow CelebA-HQ 256 checkpoint"
  fetch_gdrive 1ryhuJGz75S35GEdWDLiq4XFrsbwPdHnF "$RF_CKPT"
  sha_ok "$RF_CKPT" "$RF_SHA" || { echo "checksum mismatch for $RF_CKPT" >&2; exit 1; }
fi

# 2. LPIPS backbone: torchvision AlexNet (the LPIPS linear layers ship in eval/).
HUB=data/downloads/torch_hub/checkpoints
ALEX=$HUB/alexnet-owt-7be5be79.pth
ALEX_SHA=7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02
mkdir -p "$HUB"
if ! sha_ok "$ALEX" "$ALEX_SHA"; then
  echo "[download] AlexNet weights for LPIPS"
  curl -sSL -o "${ALEX}.part" https://download.pytorch.org/models/alexnet-owt-7be5be79.pth
  mv "${ALEX}.part" "$ALEX"
  sha_ok "$ALEX" "$ALEX_SHA" || { echo "checksum mismatch for $ALEX" >&2; exit 1; }
fi

# 3. FID feature extractor: torchvision InceptionV3 (ImageNet weights).
INC=$HUB/inception_v3_google-0cc3c7bd.pth
INC_SHA=0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef
if ! sha_ok "$INC" "$INC_SHA"; then
  echo "[download] InceptionV3 weights for FID"
  curl -sSL -o "${INC}.part" https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth
  mv "${INC}.part" "$INC"
  sha_ok "$INC" "$INC_SHA" || { echo "checksum mismatch for $INC" >&2; exit 1; }
fi

# 4. Public calibration + dev images (tracked in git; re-extracted only if missing).
PUBLIC=data/celebahq256/public_celebahq256.npz
if [ ! -f "$PUBLIC" ]; then
  SHARD=data/downloads/celebahq256/train-00000-of-00006.parquet
  mkdir -p "$(dirname "$SHARD")"
  if [ ! -f "$SHARD" ]; then
    echo "[download] CelebA-HQ 256 training shard 0"
    curl -sSL -o "${SHARD}.part" \
      "https://huggingface.co/datasets/korexyz/celeba-hq-256x256/resolve/main/data/train-00000-of-00006.parquet"
    mv "${SHARD}.part" "$SHARD"
  fi
  python -m data.celebahq256.extract_public --parquet "$SHARD"
  rm -f "$SHARD"
fi
echo "[download] done"
