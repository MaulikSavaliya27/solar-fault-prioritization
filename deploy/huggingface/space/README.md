---
title: Solar Fault Prioritization
emoji: ☀️
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: agpl-3.0
short_description: Find solar panel faults and what to repair first
---
Finds faults in solar panel photos and ranks them by priority. A study project: a technician must confirm every result.

Source code: https://github.com/MaulikSavaliya27/solar-fault-prioritization

## Example photos

Shown unchanged except for size, with thanks to their authors:

- PVIS-10K, Zhang et al. 2026, https://doi.org/10.5281/zenodo.23886365, CC BY 4.0
- Photovoltaic segmentation dataset, Kozák et al. 2025, https://imr.ciirc.cvut.cz/Datasets/PVsegmentation, https://arxiv.org/abs/2501.14587, CC BY 4.0
- Thermal PV Panel Detection and Fault Detection Dataset, Christakakis, Pechlivani and Dimou 2025, https://doi.org/10.5281/zenodo.16420123, CC BY 4.0
- sUAS Infrared Image Dataset, Schaefer 2026, https://doi.org/10.5281/zenodo.20860870, CC BY 4.0
- InfraredSolarModules, Copyright (c) 2020 Raptor Maps, Inc., MIT License, https://github.com/RaptorMaps/InfraredSolarModules/blob/master/LICENSE

The crack model learned from the EL benchmark of Pratt et al. (https://github.com/TheMakiran/BenchmarkELimages), which has no licence file.
Its photos are not shown here. Use that model for study only.
