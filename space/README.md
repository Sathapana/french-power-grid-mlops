---
title: gridcast - French electricity demand, day-ahead
emoji: ⚡
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Live day-ahead load forecasts for France and 12 regions
---

# gridcast dashboard

Day-ahead probabilistic forecasts of electricity demand for France and its 12 mainland
regions, issued every day at 12:00 Paris and scored against RTE's real-time actuals.

- Forecasts, actuals and alerts are read from the public archive
  [SathapanaC/fr-grid-archive](https://huggingface.co/datasets/SathapanaC/fr-grid-archive).
- The production model is [SathapanaC/fr-grid-model](https://huggingface.co/SathapanaC/fr-grid-model).
- Code, method and decisions: [github.com/Sathapana/french-power-grid-mlops](https://github.com/Sathapana/french-power-grid-mlops).

This Space only reads. It never trains or forecasts, and it is deployed from the
repository's `main` branch by a GitHub Actions workflow.

Data: RTE éCO2mix via ODRÉ (Licence Ouverte / Etalab 2.0); weather: Météo-France
(Etalab 2.0) and Open-Meteo (CC BY 4.0). Not affiliated with RTE.
