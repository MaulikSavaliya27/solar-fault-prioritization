<div align="center">

# ☀️ Solar Fault Prioritization

**Give it a photo of solar panels. It finds the faulty ones, ranks them by urgency and tells you what to do first.**

[![Live website](https://img.shields.io/badge/Live_website-open-1a3fae?style=for-the-badge)](https://solar-fault-finder.streamlit.app)
[![Trained models](https://img.shields.io/badge/Trained_models-download-f28c28?style=for-the-badge)](https://huggingface.co/MaulikS27/solar-fault-models)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Licence](https://img.shields.io/badge/licence-AGPL--3.0-blue)

<img src="docs/images/inspection.jpg" alt="A thermal photo of 18 judged panels. Four faulty ones are numbered by urgency, with repair steps next to them." width="900">

</div>

## Why this project

A solar farm has thousands of panels. A drone can photograph them in one flight, but someone still has to look at every photo and decide
what to repair first. This project does that first look, with **computer vision** to find the faults and **language processing** to get the
repair steps out of real maintenance manuals.

## What it can do

| Photo | Finds the panels | Names the fault | Colours the damage | Makes a repair list |
| --- | :---: | :---: | :---: | :---: |
| 🌡️ Thermal, many panels | ✅ | ✅ | | ✅ |
| 🌡️ Thermal, one panel | | ✅ | | ✅ |
| ⚡ EL photo of a cell | | ✅ | ✅ | ✅ |
| 📷 Normal photo | ✅ | | | |

In a thermal photo, bright means warm: a faulty cell heats up. In an EL photo (electroluminescence), current makes the cell glow, and
cracks stay dark.

## How it works

```mermaid
flowchart LR
    A["Photo"] --> B{"What kind<br/>of photo?"}
    B -->|Normal| C["Find panels<br/>YOLO11m"]
    B -->|"Thermal, many panels"| D["Find panels<br/>YOLO11m"]
    B -->|"Thermal, one panel"| F["Name the fault<br/>ConvNeXt-Tiny"]
    B -->|EL| G["Colour cracks<br/>and dark areas<br/>U-Net"]
    D --> E["Compare each panel<br/>with the others"]
    E -->|Looks different| F
    C --> K["Panel count"]
    F --> H["Priority score<br/>0 to 100"]
    G --> H
    H --> I["Repair list with steps<br/>from the manuals"]
```

1. **Look.** Trained models find the panels, name the faults and colour the damage.
2. **Rank.** Fixed rules, not AI, turn each fault into a score from 0 to 100:
   50% how serious it is, 30% how much is damaged, 20% how fast it gets worse. A fault with a fire or shock risk never scores low.
   All numbers are in [`configs/priority.yaml`](configs/priority.yaml).
3. **Advise.** A search model found the right pages in maintenance manuals, and a language model (Qwen3-14B) drafted the repair steps from them.
   Each step was then corrected against its page. This ran once; the website only shows the result.

## The website

<table>
<tr>
<td width="50%"><img src="docs/images/website.jpg" alt="Start page with a large solar panel where a photo can be dropped"><br><b>Full inspection.</b> Choose a photo or try one of the examples.</td>
<td width="50%"><img src="docs/images/find-panels.jpg" alt="Drone photo of a roof with a green box around each of 72 panels"><br><b>Find panels.</b> A box around every panel in a drone photo.</td>
</tr>
<tr>
<td><img src="docs/images/name-the-fault.jpg" alt="Thermal photo of one panel, named as several cell rows with 96 percent"><br><b>Name the fault.</b> Guess first, then see what the AI says.</td>
<td><img src="docs/images/plan-the-repair.jpg" alt="Sliders for the rules next to a score of 60 and its parts"><br><b>Plan the repair.</b> Change the rules and watch the ranking move.</td>
</tr>
<tr>
<td><img src="docs/images/fault-guide.jpg" alt="List of faults with a photo, a drawing, a score and the first thing to do"><br><b>Fault guide.</b> Every fault explained with a real photo.</td>
<td><img src="docs/images/photo-library.jpg" alt="Grid of example photos that can be clicked"><br><b>All photos.</b> Click any example to test it.</td>
</tr>
</table>

There is also **Scan for cracks** for EL photos. It has no picture here, because our EL photos may not be published.

## How good is it?

Measured on test photos that were kept out of the training. 1.00 is perfect.

| Task | Model | Learned from | Tested on | Score |
| --- | --- | ---: | ---: | --- |
| Find panels, normal photos | YOLO11m | 4,669 | 4,813 | **0.85** mAP50 |
| Find panels, thermal photos | YOLO11m | 141 | 45 | **0.99** mAP50 |
| Name the fault | ConvNeXt-Tiny | 18,943 | 2,367 | **85%** right, 0.75 F1 |
| Colour the damage in EL photos | U-Net with ResNet-34 | 454 | 169 | **0.36** IoU for cracks, 0.51 for dark areas |

- **mAP50:** are the panels found, with the box in the right place?
- **F1:** are faults named correctly, counting rare ones as much as common ones?
- **IoU:** how much does the coloured area overlap with what people marked? Cracks are a few pixels wide, so being slightly off costs a lot.

## The faults it knows

| Fault | Usual score | Why it matters |
| --- | :---: | --- |
| Panel gives no power | 🔴 91 | The whole panel is lost; it may be a wiring fault |
| Several cell rows | 🔴 75 | Two or more of the three cell rows are lost |
| Several hot cells | 🟠 60 | Higher risk of burning and fire |
| One cell row or diode | 🟠 56 | One of three cell rows is lost |
| One hot cell | 🟡 45 | It can burn the back of the panel |
| Cracked panel | 🟡 41 | Permanent damage that can spread |
| Shade or plants | 🟡 33 | Less power, and lasting shade can cause hot spots |
| Dirt | 🔵 27 | Less power until the panel is cleaned |

EL photos add two more: cracks and dark, inactive areas. Their score depends on how much of the cell is damaged.

## Run it on your computer

You need Python 3.12 and [Git](https://git-scm.com). No graphics card is needed.

```bash
git clone https://github.com/MaulikSavaliya27/solar-fault-prioritization.git
cd solar-fault-prioritization
pip install torch torchvision huggingface_hub -r requirements-web.txt
hf download MaulikS27/solar-fault-models --include "models/*" --local-dir .
hf download MaulikS27/solar-fault-models --include "examples/**" --local-dir runs
python -m uvicorn webapp.app:app --port 7860
```

Then open http://localhost:7860. On Windows, once the files are there, you can also double-click `start_website.bat`.

## What is where

| Folder | What is in it |
| --- | --- |
| [`webapp/`](webapp) | The website: FastAPI behind, plain HTML, CSS and JavaScript in front |
| [`solar_fault/`](solar_fault) | Models, training, scoring and manual search |
| [`solar_data/`](solar_data) | Downloads, checks and merges the datasets |
| [`configs/`](configs) | Priority rules, repair advice and training settings |
| [`notebooks/`](notebooks) | The models from structure to evaluation |
| [`slurm/`](slurm) | Training on a cluster with one command |
| [`deploy/`](deploy) | Free hosting on Streamlit and Hugging Face |
| [`tests/`](tests) | Automatic tests: `pip install pytest httpx`, then `python -m pytest` |

**More to read:** [getting the data and training the models](docs/training.md) · [putting the website online](docs/web_deployment.md)

## Limits

- ⚠️ **A study project. A qualified technician must confirm every fault before any repair.**
- In normal photos it finds the panels, but not their faults.
- In a photo with many panels, a problem that all panels share is not found, and faint hot spots can be missed.
- Photos from other cameras can give worse results. This has not been measured yet.
- No technician has checked the repair steps and the priority rules yet.

## Data and thanks

| Dataset | Used for | Licence |
| --- | --- | --- |
| [PVIS-10K](https://doi.org/10.5281/zenodo.23886365), Zhang et al. | Panels, normal photos | CC BY 4.0 |
| [CTU Prague](https://imr.ciirc.cvut.cz/Datasets/PVsegmentation), Kozák et al. | Panels, normal and thermal | CC BY 4.0 |
| [Thermal PV Panel Detection](https://doi.org/10.5281/zenodo.16420123), Christakakis et al. | Panels, thermal | CC BY 4.0 |
| [InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules), © 2020 Raptor Maps, Inc. | Thermal faults | [MIT](https://github.com/RaptorMaps/InfraredSolarModules/blob/master/LICENSE) |
| [sUAS Infrared](https://doi.org/10.5281/zenodo.20860870), Schaefer | Thermal faults | CC BY 4.0 |
| [EL benchmark](https://github.com/TheMakiran/BenchmarkELimages), Pratt et al. | Cracks and dark areas | None given |

The pictures on this page show photos from the first five, with our results drawn on them.

The code is under [AGPL-3.0](LICENSE), because the panel finder uses Ultralytics YOLO. The datasets keep their own licences and are not part
of this repository.
