---
title: "Entregable semana 14: resultados finales reproducibles"
author:
  - Gerson Andre Garrido Mansilla
  - Renzo Elvis Cerron Tome
date: 2026-12-18
lang: es
---

# Entregable semana 14

El curso pide para esta semana tablas y figuras finales reproducibles, y las tarjetas de datos y de
modelo con sus sesgos y limitaciones. Esta carpeta reúne ese material.

| Archivo | Contenido |
|---|---|
| [`entregable_semana14.ipynb`](entregable_semana14.ipynb) | Cuaderno principal: tablas finales, diferencias con IC 95 % y figura final, regenerados desde `docs/figs/sprint13/*_report.csv` |
| [`build_notebook.py`](build_notebook.py) | Genera el cuaderno (`uv run python docs/entregable_semana14/build_notebook.py`, luego `uv run jupyter nbconvert --to notebook --execute --inplace docs/entregable_semana14/entregable_semana14.ipynb`) |
| [`model_card.md`](model_card.md) | Tarjeta de modelo final: U-Net desplegada y TerraMind + rama, con sesgos y limitaciones |
| [`data_card.md`](data_card.md) | Tarjeta de datos final (en español), con sesgos y limitaciones |
| [`figs/`](figs/) | Las cuatro figuras del cuaderno y `tabla_final.csv` |

**Resultados de partida (sprint 13, [`sprint13_ablacion_slicing.md`](../sprint13_ablacion_slicing.md)).**
- M2 (rama a resolución completa) se adopta: +0.017 de IoU en TerraMind y en Prithvi.
- M4 (índices MNDWI y NDWI como canales) no se adopta.
- Mejor configuración en `peru-dev`: TerraMind v1-B + rama, 0.9459 ± 0.0014, frente a la U-Net de
  la misma instancia, 0.9389 ± 0.0007.

**Mejoras de esta semana.** El estado de cada una está en la sección 5 del cuaderno.
