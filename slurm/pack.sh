#!/bin/bash
# Pack what the website and the backup need into one file: results, logs, older models and example photos.
# The four main models (folder models/) are left out: they are already downloaded. Deletes nothing. No GPU, no Slurm job.
#   bash slurm/pack.sh
cd "$(dirname "$0")/.." || exit 1
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
OUT=for_website.tar
$PY -m solar_data.pick_examples || echo "WARNING: some example photos are missing, going on"
# proof that the models left out are the same files as in models/
sha256sum models/*.pt runs/*/best.pt runs/*/weights/best.pt > runs/checksums.txt 2>/dev/null
rm -f "$OUT.part"
tar -cf "$OUT.part" --exclude='last*' --exclude='runs/smoke*' --exclude='runs/cls_convnext/best.pt' --exclude='runs/seg_unet/best.pt' \
    --exclude='runs/det_*/weights' logs runs/[a-z]* || { echo "PACKING FAILED"; exit 1; }
mv "$OUT.part" "$OUT"
echo; tar -tf "$OUT" | grep -E 'best\.pt$|examples\.json$|report/.*html$|advice\.json$'
echo; echo "Download this file:  $PWD/$OUT"
echo "size in bytes: $(stat -c %s "$OUT")"
sha256sum "$OUT"
