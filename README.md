# Solar fault prioritization

Turns solar-panel images (thermal, EL, RGB) into a ranked maintenance list.

**Status:** data pipeline and stage 1 (panel detection) are written. Fault classification, segmentation, history,
manual search, scoring and recommendations come next.

| Set | Task | Sources |
| --- | --- | --- |
| `det_rgb` | RGB panel detection | PVIS-10K (all 10,065 photos) + CTU RGB |
| `det_thermal` | Thermal panel detection | Zenodo 16420123 + CTU thermal |
| `thermal_cls` | Thermal fault classification | InfraredSolarModules + sUAS IR |
| `el_seg` | EL damage segmentation | Pratt benchmark + MultiSolSegment |
| `det_el` | EL defect detection | PVEL-AD (after access is granted) |

## Run on the cluster (20 GB soft / 25 GB hard quota)

From the login node, in the repo folder. Find partition names with `sinfo`.

```bash
bash slurm/check_cluster.sh                                # 1. look at the cluster
bash slurm/setup_env.sh data                               # 2. small packages
mkdir -p logs && sbatch slurm/prepare_data.sbatch          # 3. build the data; resubmit if it stops
tail -f logs/prepare_data_*.out                            #    must end with "ALL DONE"
bash slurm/setup_env.sh train                              # 4. PyTorch + YOLO, only after the data is built
sbatch --partition=GPU_PARTITION slurm/smoke.sbatch        # 5. must end with "SMOKE PASSED"
sbatch --partition=GPU_PARTITION slurm/train_det.sbatch    # 6. RGB detector
sbatch --partition=GPU_PARTITION slurm/train_det.sbatch configs/detect_thermal.yaml   # 7. after 6 finishes
```

- If compute nodes have no internet, step 3 says so. Run `bash run_all.sh` on the login node inside `tmux` instead.
- If the cluster has a PyTorch module, run `export PYTORCH_MODULE=<name>` before step 2. This saves 5-7 GB.
- If a job is rejected for its time limit, add for example `--time=12:00:00`. Training resumes where it stopped.

Expected disk use (estimates): about 14 GB while building data, 15-18 GB while training. Storage limits are in
`configs/storage_quota25.env`. The log prints a size projection after each PVIS-10K station. If it is above 7 GB, cancel the
job, delete `data/merged/pvis10k_yolo`, set `PVIS_SIDE=1280` and resubmit. That keeps every photo.

## Notes on the data

Manual downloads (the script prints what to do):
- **MultiSolSegment**: get the files from https://doi.org/10.21948/2587738, put them in `data/downloads/multisolsegment/`, run `bash run_all.sh` again; it rebuilds `el_seg` with both sources.
- **PVEL-AD**: after access, put the archive in `data/downloads/pvel_ad/`, run `bash run_all.sh` again. Check its size against your quota first.

## Check before training

CTU and MultiSolSegment have not been checked on the real files yet. The readers auto-detect COCO, VOC and YOLO annotations, but check each new source once:

```bash
python3 -m solar_data.inspect_data data/raw/zenodo_det
```

1. **Zenodo 16420123** (checked on the real files): one unnamed class, `panel`. Only 252 of its 353 images are unique, and
   34 of its 35 test images also appear in train or val. The merge drops the copies and keeps each image in one split, so
   results are not comparable with papers that use the published split.
2. **sUAS IR** (checked on the real files): class folders are numbered 1-8; `configs/thermal_taxonomy.yaml` maps them.
3. **CTU**: RGB and thermal images are told apart by folder/file names, then by size. The log should say about 136 RGB / 74 thermal.
4. **MultiSolSegment**: the channel order of the 4-channel masks is set in `configs/el_seg_classes.yaml` (dark, busbar, crack, non-cell, from the DuraMAT page). Confirm it on a few samples.

## What the merge does

- **Unified classes** are set in `configs/`. Every row in `index.csv` keeps `orig_label` and `source`, so you can re-map without downloading again.
- **Leakage control**: exact duplicates (thermal) and flip/rotation copies (EL, perceptual hash) are grouped, and cross-source duplicates are dropped. All crops of one module, and all tiles of one image, stay in one split. PVIS-10K keeps its official train/test stations.
- **Official test sets are kept.** When a group spans several official splits, it goes to the stricter one (test > val > train). For Pratt this moves about 100 cells from train to test; use `--keep-official-split` to keep the original split exactly.
- **PVIS-10K** (5280x3956 photos) is shrunk to `--max-side` by `pvis_stream`. The authors' 10 test stations stay test-only; stations 010 and 029 are taken from training for validation. `det_rgb/data.yaml` lists its folders next to the CTU ones, so one YOLO run trains on both.
- **Tiling** (other large images in `merge_detection`): frames over 1.5x the tile size are cut into 1280 px tiles with 20% overlap. Only 10% of empty tiles are kept.
- **Class imbalance**: `thermal_cls/classes.json` has suggested class weights (Normal is about half the data).
- **Licences**: `--commercial-safe` in `merge_el_seg` drops the ELPV-derived images (CC BY-NC-SA). PVEL-AD is research-only. The Pratt benchmark has no licence file.

## Safety

Archives are extracted each into its own folder. Absolute paths, `..` paths, symlinks and macOS junk are skipped, and executable bits are removed. Nothing inside a dataset is run. Non-data files are listed after extraction for you to inspect.

## Tests

`pip install pytest && python -m pytest`. They cover the official splits, storage limits, resuming, and rebuilding.
