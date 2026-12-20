# Solar fault prioritization

Turns solar-panel images (thermal, EL, RGB) into a ranked maintenance list.

**Status:** finished for a study project: data pipeline, four trained models, manual search with repair steps, priority score and an
interactive website. Not done: faults in normal (RGB) photos, tests with other cameras, and a check by a technician.

## Try the website

On Windows, double-click `start_website.bat`; it opens http://127.0.0.1:7860. It needs the trained models in `models/` and shows example
photos from `runs/examples/`. Neither is in this repository. Other systems and hosting: `docs/web_deployment.md`.

| Part | Where |
| --- | --- |
| Models from structure to evaluation | `notebooks/solar_fault_models.ipynb` |
| One command for the whole cluster run | `slurm/run_everything.sh` |
| Scoring rules and advice, editable | `configs/priority.yaml`, `configs/advice.yaml` |
| Web app and how to deploy it | `webapp/`, `docs/web_deployment.md` |

| Set | Task | Sources |
| --- | --- | --- |
| `det_rgb` | RGB panel detection | PVIS-10K (all 10,065 photos) + CTU RGB |
| `det_thermal` | Thermal panel detection | Zenodo 16420123 + CTU thermal |
| `thermal_cls` | Thermal fault classification | InfraredSolarModules + sUAS IR |
| `el_seg` | EL damage segmentation | Pratt benchmark + MultiSolSegment |
| `det_el` | EL defect detection | PVEL-AD (after access is granted) |

## Run on the cluster (20 GB soft / 25 GB hard quota)

### 1. Get the data

The images are not in this repository (over 30 GB). This one command downloads them from their original sources, shrinks them to fit
the quota and merges them into the training sets:

```bash
git clone https://github.com/MaulikSavaliya27/solar-fault-prioritization.git && cd solar-fault-prioritization
bash download_data.sh              # submits a Slurm job; add --here if compute nodes have no internet
bash download_data.sh --status     # shows which sets are ready
```

### 2. Train

This also runs step 1 if the data is not there yet. From the login node, in the repo folder:

```bash
bash slurm/check_cluster.sh        # look at the cluster first
bash slurm/run_everything.sh       # submit everything; you can log out afterwards
squeue -u $USER                    # watch it
```

It submits at most two jobs, because student accounts are often allowed only a few: the data job (skipped if the data is complete or
that job is already in the queue), then one training job that installs PyTorch, tests all models shortly, trains the baseline,
classifier, segmentation, RGB detector and thermal detector one after the other, and writes the report. Results: `runs/report/solar_fault_models.html` and the weights in `models/`.

- **It keeps going by itself.** Before a time limit, a job saves, goes back in the queue and resumes. After a node failure Slurm restarts
  it. After an error it retries 3 times, then goes on with the next model and lists the problem at the end of the log in `logs/`.
- **Running the command again is safe.** Finished work is skipped.
- If compute nodes have no internet: `bash slurm/run_everything.sh --prep-on-login`, inside `tmux`.
- To choose the partition: `PARTITION=<name> bash slurm/run_everything.sh`.
- If the cluster has a PyTorch module, run `export PYTORCH_MODULE=<name>` first. This saves 5-7 GB.

Expected disk use (estimates): about 14 GB while building data, 15-18 GB while training. Storage limits are in
`configs/storage_quota25.env`. The log prints a size projection after each PVIS-10K station. If it is above 7 GB, cancel the
job, delete `data/merged/pvis10k_yolo`, set `PVIS_SIDE=1280` and resubmit. That keeps every photo.

## Notes on the data

Manual downloads (the script prints what to do):
- **MultiSolSegment**: get the files from https://doi.org/10.21948/2587738, put them in `data/downloads/multisolsegment/`, run `bash download_data.sh` again; it rebuilds `el_seg` with both sources.
- **Pratt EL set, only if the cluster cannot reach github.com**: on a network that can, open
  https://github.com/TheMakiran/BenchmarkELimages, choose Code > Download ZIP, and put the zip in `data/downloads/pratt/`. Then run
  `bash slurm/run_everything.sh` again. Until then every other model still trains; only segmentation waits. Delete the zip afterwards.
- **PVEL-AD**: after access, put the archive in `data/downloads/pvel_ad/`, run `bash download_data.sh` again. Check its size against your quota first.

## Check before training

MultiSolSegment has not been checked on the real files yet. The readers auto-detect COCO, VOC and YOLO annotations, but check each new source once:

```bash
python3 -m solar_data.inspect_data data/raw/zenodo_det
```

1. **Zenodo 16420123** (checked on the real files): one unnamed class, `panel`. Only 252 of its 353 images are unique, and
   34 of its 35 test images also appear in train or val. The merge drops the copies and keeps each image in one split, so
   results are not comparable with papers that use the published split.
2. **sUAS IR** (checked on the real files): class folders are numbered 1-8; `configs/thermal_taxonomy.yaml` maps them.
3. **CTU**: RGB and thermal images are told apart by folder/file names, then by size. The log should say 53 RGB / 16 thermal (the images that have panel labels). Its label files contain repeated panels and lines with two panels joined; the reader repairs both. Frames of one video or flight stay in one split.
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

`pip install pytest httpx fastapi python-multipart && python -m pytest`. They cover the data rules, resuming, metrics, scoring, the web app,
and the Slurm chain (with stand-ins for the Slurm commands).

## Licence

AGPL-3.0 (see `LICENSE`), because the detector uses Ultralytics YOLO. This is a free study project. The datasets keep their own
licences and are not part of this repository; some allow research or non-commercial use only.
