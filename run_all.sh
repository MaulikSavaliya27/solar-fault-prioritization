#!/usr/bin/env bash
# Download the open datasets and build every merged set within a disk quota.
#
# Usage: bash run_all.sh [data_root] [profile]
#   data_root  relative paths are relative to this script's folder (default: data)
#   profile    quota25 (default) or quota50; limits are in configs/storage_<profile>.env
#
# Safe to re-run: finished parts are skipped. Exits 1 and lists the steps if any failed.
set -uo pipefail
cd "$(dirname "$0")"
ROOT="${1:-data}"
PROFILE="${2:-quota25}"
[ -f "configs/storage_$PROFILE.env" ] || { echo "unknown profile: $PROFILE"; exit 2; }
source "configs/storage_$PROFILE.env"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
FAILED=()
step() { local name="$1"; shift; echo; echo "== $name"; "$@" || { echo "!! $name FAILED"; FAILED+=("$name"); return 1; }; }

# a set is marked ready only when all its sources are in, so training never starts on half a dataset
have() { compgen -G "$ROOT/raw/$1/*/.extracted" > /dev/null; }
ready() { local set="$1"; shift; if "$@"; then touch "$ROOT/merged/.ready_$set"; else FAILED+=("$set is incomplete"); fi; }

mkdir -p "$ROOT/merged"
rm -f "$ROOT"/merged/.ready_*
echo "profile $PROFILE: PVIS-10K at $PVIS_SIDE px, max $PVIS_BUDGET GB; data folder max $DATA_LIMIT GB"
quota -s 2>/dev/null || true

# 1. small open sets: archives are deleted right after safe extraction
step "download small sets" "$PY" -m solar_data.download --root "$ROOT" --delete-archives \
    --sources ism suas_ir zenodo_det ctu multisolsegment pvel_ad

# 2. classification and segmentation sets
CLS=0; DET=0
step "thermal_cls" "$PY" -m solar_data.merge_thermal_cls --root "$ROOT" --out "$ROOT/merged/thermal_cls" && CLS=1

# el_seg is rebuilt when a source was added since the last build (e.g. MultiSolSegment)
SEG="$ROOT/merged/el_seg"
WANT="pratt"
[ -d "$ROOT/raw/multisolsegment" ] && WANT="pratt multisolsegment"
if [ "$(cat "$SEG/.sources" 2>/dev/null)" != "$WANT" ]; then
    # only replace an existing el_seg once the Pratt images are really here
    if step "download pratt" "$PY" -m solar_data.download --root "$ROOT" --sources pratt \
        && step "el_seg" "$PY" -m solar_data.merge_el_seg --root "$ROOT" --out "$SEG"; then
        echo "$WANT" > "$SEG/.sources"
        rm -rf "$ROOT/raw/pratt"   # el_seg keeps its own copy; re-downloaded if a rebuild is needed
    fi
fi

# 3. full PVIS-10K, one station zip at a time (zip deleted after each station; resumable)
PVIS=0
step "pvis10k" "$PY" -m solar_data.pvis_stream --root "$ROOT" --out "$ROOT/merged/pvis10k_yolo" \
    --max-side "$PVIS_SIDE" --budget-gb "$PVIS_BUDGET" --data-limit-gb "$DATA_LIMIT" && PVIS=1

# 4. detection sets (det_rgb's data.yaml also points at the streamed PVIS-10K folders)
step "det_rgb det_thermal" "$PY" -m solar_data.merge_detection --root "$ROOT" --out "$ROOT/merged" --sets det_rgb det_thermal && DET=1
if [ -d "$ROOT/raw/pvel_ad" ]; then
    step "det_el" "$PY" -m solar_data.merge_detection --root "$ROOT" --out "$ROOT/merged" --sets det_el
fi
cls_ok() { [ $CLS = 1 ] && have ism && have suas_ir; }
seg_ok() { [ "$(cat "$SEG/.sources" 2>/dev/null)" = "$WANT" ]; }
rgb_ok() { [ $DET = 1 ] && [ $PVIS = 1 ] && have ctu && [ -f "$ROOT/merged/det_rgb/data.yaml" ]; }
thermal_ok() { [ $DET = 1 ] && have zenodo_det && have ctu && [ -f "$ROOT/merged/det_thermal/data.yaml" ]; }
ready thermal_cls cls_ok; ready el_seg seg_ok; ready det_rgb rgb_ok; ready det_thermal thermal_ok

echo; echo "== disk used"; du -sh "$ROOT"/*/* 2>/dev/null; du -sh "$ROOT"
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "NOT COMPLETE. Problems:"; printf '  - %s\n' "${FAILED[@]}"
    echo "Fix the cause above and run the same command again; finished parts are skipped."
    exit 1
fi
echo "ALL DONE: merged sets are in $ROOT/merged"
