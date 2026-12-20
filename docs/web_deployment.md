# Putting the system on the web

## How it works

```
browser  ->  FastAPI server (webapp/app.py)  ->  the trained models in models/ (runs on CPU)
upload a photo      checks the file                 find panels, classify or segment, score, rank
                                                    <- ranked list, boxes on the photo, downloadable report
```

- No GPU and no Slurm are needed once the models are trained. Training happens on the cluster; the website only uses the weights.
- No Qwen is needed. Advice text comes from `configs/advice.yaml` and `configs/manual_advice.json` (drafted by Qwen on the cluster, then corrected).
- Photos are analysed in memory and not stored. To compare two inspections, the user uploads the earlier report file.

## Steps

1. **Get the weights.** The `report` job collects them in `models/` on the cluster. Copy that folder to this PC with MobaXterm
   (left-hand file panel), into the repository folder. Do this before your cluster account ends.
2. **Try it locally:** double-click `start_website.bat` (Windows). It installs the packages once, then opens http://127.0.0.1:7860.
   On other systems:
   ```bash
   pip install torch torchvision -r requirements-web.txt
   uvicorn webapp.app:app --port 7860          # open http://localhost:7860
   ```
   The example photos come from `runs/examples` (made on the cluster by `bash slurm/pack.sh`). Without them the site works with uploads only.
3. **Put it online** with the `Dockerfile`, on any host that runs containers. Plan for at least 4 GB of memory. `models/` is not in Git,
   so upload it to the host separately.

   **Streamlit Community Cloud, free** (no 30-day rule; about 2.7 GB of memory, the site needs about 1.7): on https://share.streamlit.io choose
   this repository, branch `main` and the main file `deploy/streamlit/streamlit_app.py`. Python 3.12 to 3.14 work. The models and example photos come
   from https://huggingface.co/MaulikS27/solar-fault-models. After changing a model, run `python deploy/streamlit/upload_files.py` and write the
   new revision into `deploy/streamlit/page.py`. The site sleeps after 12 hours without visitors; a visitor wakes it with one click.

   **Hugging Face, free** (checked December 2026: up to 2 Gradio Spaces on ZeroGPU, for accounts older than 30 days with a verified email):
   double-click `put_online.bat`, or run `hf auth login` and `python deploy/huggingface/upload.py`. It creates the Space, uploads and waits.
   By hand: `python deploy/huggingface/build_space.py ../hf_space` collects the code, the models and the allowed example photos in one folder. Upload
   that folder to a new Space with the Gradio SDK and ZeroGPU hardware. Photos are analysed on the shared GPU. Each visitor has a few free GPU
   minutes a day; after that the page uses the processor.

   **Hugging Face, PRO plan** (9 USD a month): a Docker Space with the two files in `deploy/huggingface/docker/` and the `models/` folder.
4. **Check** `/api/health` on the live site: it lists which image types are ready.

## Decide before going public

| Question | Why it matters |
|---|---|
| YOLO licence | Settled: Ultralytics YOLO is AGPL-3.0, so this project is public under the same licence and the site links to its source. Keep the repository public, up to date with the live site, and the link in place. |
| Example photos | PVIS-10K, CTU, Zenodo 16420123 and sUAS IR are CC BY 4.0, InfraredSolarModules is MIT: they may be shown with credit. The EL photos (Pratt) have no licence, so `build_space.py` leaves them out. |
| Dataset licences | Part of the Pratt EL set comes from ELPV (CC BY-NC-SA, non-commercial) and the Pratt set has no licence file. Fine for study; check before any commercial use. |
| Who may use it | The app has no login and no rate limit. Add both, or keep the link private, before sharing it widely. |
| Responsibility | Results can be wrong. The page says that a technician must confirm every fault; keep that notice. |

## Later

- A review of the AI-written advice by a PV technician.
- Accounts and a database, so inspections are compared without uploading the earlier report.
