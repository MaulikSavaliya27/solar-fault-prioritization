# Putting the system on the web

## How it works

```
browser  ->  FastAPI server (webapp/app.py)  ->  the trained models in models/ (runs on CPU)
upload a photo      checks the file                 find panels, classify or segment, score, rank
                                                    <- ranked list, boxes on the photo, downloadable report
```

- No GPU and no Slurm are needed once the models are trained. Training happens on the cluster; the website only uses the weights.
- No Qwen is needed. Advice text comes from `configs/advice.yaml`.
- Photos are analysed in memory and not stored. To compare two inspections, the user uploads the earlier report file.

## Steps

1. **Get the weights.** The `report` job collects them in `models/` on the cluster. Copy that folder to this PC with MobaXterm
   (left-hand file panel), into the repository folder. Do this before your cluster account ends.
2. **Try it locally:**
   ```bash
   pip install torch torchvision -r requirements-web.txt
   uvicorn webapp.app:app --port 7860          # open http://localhost:7860
   ```
3. **Put it online** with the `Dockerfile`, on any host that runs containers. Plan for at least 4 GB of memory. `models/` is not in Git,
   so upload it to the host separately. On Hugging Face Spaces, choose the Docker type and add `models/` with Git LFS.
4. **Check** `/api/health` on the live site: it lists which image types are ready.

## Decide before going public

| Question | Why it matters |
|---|---|
| YOLO licence | Ultralytics YOLO is AGPL-3.0. A public website using it must offer its full source code to visitors, or you need their paid licence. The repository is private now, so this must be settled first. A detector with a permissive licence is the third option. |
| Dataset licences | Part of the Pratt EL set comes from ELPV (CC BY-NC-SA, non-commercial) and the Pratt set has no licence file. Fine for study; check before any commercial use. |
| Who may use it | The app has no login and no rate limit. Add both, or keep the link private, before sharing it widely. |
| Responsibility | Results can be wrong. The page says that a technician must confirm every fault; keep that notice. |

## Later

- Advice written by a language model with passages from equipment manuals (stages 5 and 7), with the fixed advice as backup.
- Accounts and a database, so inspections are compared without uploading the earlier report.
