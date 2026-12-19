"""Builds entregable_semana14.ipynb (course deliverable, week 14).

    uv run python docs/entregable_semana14/build_notebook.py
    uv run jupyter nbconvert --to notebook --execute --inplace docs/entregable_semana14/entregable_semana14.ipynb

Every number in the notebook is read from the slice reports committed in docs/figs/sprint13/
(copies of outputs/sprint13/report/, produced by scripts/slice_report.py on the sprint-13 runs).
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md(
        "# Entregable semana 14: resultados finales reproducibles\n\n"
        "**Proyecto de tesis.** Segmentación de áreas inundadas en imágenes Sentinel-2 del Perú con "
        "modelos fundacionales geoespaciales. Maestría en Ciencias con mención en Inteligencia "
        "Artificial, UNI.\n\n"
        "**Autores:** Gerson Andre Garrido Mansilla y Renzo Elvis Cerron Tome.\n\n"
        "Este cuaderno regenera las tablas y la figura finales del último sprint a partir de los "
        "reportes por segmento guardados en el repositorio (`docs/figs/sprint13/*_report.csv`). "
        "No entrena nada ni lee las particiones de prueba. El detalle del diseño está en "
        "[`docs/sprint13_ablacion_slicing.md`](../sprint13_ablacion_slicing.md).\n\n"
        "**Resumen.**\n"
        "- **M2 (rama a resolución completa) se adopta:** +0.017 de IoU en TerraMind y en Prithvi. "
        "La mejora está en la franja del borde del agua y en los cuerpos menores de 1 ha.\n"
        "- **M4 (índices MNDWI y NDWI como canales de la U-Net) no se adopta:** no mueve el IoU.\n"
        "- **Mejor configuración en `peru-dev`: TerraMind v1-B con la rama, 0.9459 ± 0.0014**, "
        "por encima de la U-Net entrenada en la misma instancia (0.9389 ± 0.0007)."
    ),
    code(
        "from pathlib import Path\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'pyproject.toml').exists())\n"
        "REP = ROOT / 'docs' / 'figs' / 'sprint13'\n"
        "OUT = ROOT / 'docs' / 'entregable_semana14'\n\n"
        "def load(name):\n"
        "    t = pd.read_csv(REP / f'{name}_report.csv')\n"
        "    return t[t['chips'] == 'todos los recortes'].set_index(['slice', 'value'])\n\n"
        "rep = {n: load(n) for n in ['m4', 'm2_terramind', 'm2_prithvi', 'fm_vs_unet_terramind',\n"
        "                            'fm_vs_unet_prithvi', 'gap_terramind_ref']}\n"
        "{k: len(v) for k, v in rep.items()}"
    ),
    md(
        "## 1. Segmentos usados\n\n"
        "Todas las cifras son IoU de agua (o *recall*) en `peru-dev` (174 recortes), media ± "
        "desviación estándar de 3 semillas. Los segmentos se definieron antes de correr "
        "(`src/floodseg/slices.py`):\n\n"
        "| Segmento | Qué mide |\n|---|---|\n"
        "| Global | IoU de agua en todos los píxeles válidos |\n"
        "| Franja del borde (≤ 1 px) | IoU en la franja de 1 píxel alrededor del borde del agua |\n"
        "| Cuerpos < 1 ha | *Recall* del agua en cuerpos de agua menores de 1 ha |\n"
        "| Bajo contraste | IoU en píxeles con NDWI entre −0.1 y 0.1 |\n"
        "| Lejos del borde | IoU tolerante: solo píxeles a ≥ 1.5 px del borde |\n"
        "| Etiqueta ok / dudosa | IoU en recortes cuya etiqueta pasa o no la regla de "
        "`docs/peru_doubtful_chips.md` |"
    ),
    code(
        "SEG = {\n"
        "    'Global (IoU)': (('all', 'all'), 'iou'),\n"
        "    'Franja del borde (IoU)': (('distance to water edge', 'edge (≤1 px)'), 'iou'),\n"
        "    'Cuerpos < 1 ha (recall)': (('water body size', '<1 ha'), 'recall'),\n"
        "    'Bajo contraste (IoU)': (('contrast', 'low (-0.1 to 0.1)'), 'iou'),\n"
        "    'Lejos del borde (IoU)': (('tolerant', 'scored (≥1.5 px from edge)'), 'iou'),\n"
        "    'Etiqueta ok (IoU)': (('label quality', 'ok'), 'iou'),\n"
        "    'Etiqueta dudosa (IoU)': (('label quality', 'doubtful'), 'iou'),\n"
        "}\n"
        "# (nombre, reporte, lado): 'ref' = referencia del reporte, 'var' = variante.\n"
        "CONFIGS = [\n"
        "    ('U-Net (referencia)', 'm4', 'ref'),\n"
        "    ('U-Net + índices (M4)', 'm4', 'var'),\n"
        "    ('TerraMind v1-B', 'm2_terramind', 'ref'),\n"
        "    ('TerraMind v1-B + rama (M2)', 'm2_terramind', 'var'),\n"
        "    ('Prithvi-EO-2.0', 'm2_prithvi', 'ref'),\n"
        "    ('Prithvi-EO-2.0 + rama (M2)', 'm2_prithvi', 'var'),\n"
        "]\n\n"
        "rows = []\n"
        "for name, r, side in CONFIGS:\n"
        "    row = {'Configuración': name}\n"
        "    for seg, (key, metric) in SEG.items():\n"
        "        x = rep[r].loc[key]\n"
        "        row[seg] = f\"{x[f'{side}_{metric}']:.4f} ± {x[f'{side}_{metric}_std']:.4f}\"\n"
        "    rows.append(row)\n"
        "tabla1 = pd.DataFrame(rows).set_index('Configuración')\n"
        "tabla1"
    ),
    md(
        "## 2. Efecto de cada cambio (diferencia con IC 95 %)\n\n"
        "Diferencia de la variante menos su referencia, con el intervalo de confianza del 95 % "
        "por *bootstrap* de recortes que calcula `scripts/slice_report.py`. La comparación con "
        "la U-Net es descriptiva: son modelos distintos."
    ),
    code(
        "COMPARISONS = [\n"
        "    ('M4: U-Net + índices − U-Net', 'm4'),\n"
        "    ('M2: TerraMind + rama − TerraMind', 'm2_terramind'),\n"
        "    ('M2: Prithvi + rama − Prithvi', 'm2_prithvi'),\n"
        "    ('TerraMind − U-Net', 'gap_terramind_ref'),\n"
        "    ('TerraMind + rama − U-Net', 'fm_vs_unet_terramind'),\n"
        "    ('Prithvi + rama − U-Net', 'fm_vs_unet_prithvi'),\n"
        "]\n"
        "rows = []\n"
        "for name, r in COMPARISONS:\n"
        "    row = {'Comparación': name}\n"
        "    for seg, (key, metric) in list(SEG.items())[:5]:\n"
        "        x = rep[r].loc[key]\n"
        "        row[seg] = f\"{x[f'd_{metric}']:+.4f} [{x[f'd_{metric}_lo']:+.4f}; {x[f'd_{metric}_hi']:+.4f}]\"\n"
        "    rows.append(row)\n"
        "tabla2 = pd.DataFrame(rows).set_index('Comparación')\n"
        "tabla2"
    ),
    md(
        "## 3. Figura final\n\n"
        "Diferencia con la U-Net de la misma instancia, por segmento, con su IC 95 %. Muestra en "
        "una sola vista por qué TerraMind perdía frente a la U-Net (bordes y cuerpos pequeños) y "
        "cómo la rama M2 cierra esa brecha sin cambiar nada lejos del borde."
    ),
    code(
        "segs = ['Global (IoU)', 'Franja del borde (IoU)', 'Cuerpos < 1 ha (recall)',\n"
        "        'Bajo contraste (IoU)', 'Lejos del borde (IoU)']\n"
        "series = [('TerraMind', 'gap_terramind_ref', '#EE6677', ''),\n"
        "          ('TerraMind + rama', 'fm_vs_unet_terramind', '#EE6677', '//'),\n"
        "          ('Prithvi + rama', 'fm_vs_unet_prithvi', '#228833', '//')]\n"
        "fig, ax = plt.subplots(figsize=(8, 3.6))\n"
        "y = np.arange(len(segs))\n"
        "h = 0.26\n"
        "for i, (lab, r, col, hatch) in enumerate(series):\n"
        "    d, lo, hi = [], [], []\n"
        "    for s in segs:\n"
        "        key, metric = SEG[s]\n"
        "        x = rep[r].loc[key]\n"
        "        d.append(x[f'd_{metric}']); lo.append(x[f'd_{metric}_lo']); hi.append(x[f'd_{metric}_hi'])\n"
        "    d, lo, hi = map(np.array, (d, lo, hi))\n"
        "    ax.barh(y + (i - 1) * h, d, h, color=col, alpha=0.85 if hatch else 0.45,\n"
        "            hatch=hatch, edgecolor='white', label=lab)\n"
        "    ax.errorbar(d, y + (i - 1) * h, xerr=[d - lo, hi - d], fmt='none', ecolor='#222222',\n"
        "                capsize=2, lw=0.8)\n"
        "ax.axvline(0, color='#222222', lw=0.8)\n"
        "ax.set_yticks(y, segs)\n"
        "ax.invert_yaxis()\n"
        "ax.set_xlabel('Diferencia con la U-Net (misma instancia), IC 95 %')\n"
        "ax.legend(frameon=False, loc='lower right')\n"
        "ax.spines[['top', 'right']].set_visible(False)\n"
        "fig.tight_layout()\n"
        "fig.savefig(OUT / 'fig_final_vs_unet.png', dpi=200)\n"
        "plt.show()"
    ),
    md(
        "## 4. Lectura\n\n"
        "1. **M2 explica la diferencia principal entre modelos.** Sin la rama, TerraMind pierde "
        "frente a la U-Net casi solo en la franja del borde y en los cuerpos pequeños; lejos del "
        "borde, los dos son iguales. Con la rama, TerraMind supera a la U-Net en el IoU global. "
        "La ventaja de la U-Net venía de la resolución de salida, no del codificador.\n"
        "2. **M4 no aporta.** Los índices de agua como canales no mejoran la U-Net, tampoco en el "
        "agua de bajo contraste a la que apuntaban.\n"
        "3. **La calidad de la etiqueta pone un techo.** En los recortes con etiqueta dudosa el "
        "IoU cae a ≈ 0.85 para todos los modelos, frente a 0.93–0.95 en los recortes ok "
        "(tabla 1). Parte del error medido es error de la etiqueta.\n"
        "4. **Umbral de ruido.** Repetir la misma corrida cambia el IoU hasta en 0.0047 "
        "(`docs/m1_hallazgos.md`); diferencias menores no se leen como mejora."
    ),
    md(
        "## 5. Mejoras en curso (semana 14)\n\n"
        "Esta sección se irá completando en la rama `entregable-semana-14`.\n\n"
        "| Mejora | Tipo | Estado |\n|---|---|---|\n"
        "| Tabla y figura finales reproducibles (este cuaderno) | Local, sin costo | Hecho |\n"
        "| *Model card* final (U-Net desplegada y TerraMind + rama) con sesgos y limitaciones "
        "| Local, sin costo | En curso |\n"
        "| *Data card* final en español, con sesgos y limitaciones | Local, sin costo | En curso |\n"
        "| Control \"rama sola\" (la CNN de la rama sin el modelo fundacional) para atribuir M2 a "
        "la resolución | RunPod, ≈ 3 corridas | Decisión de los autores |\n"
        "| Tiempo de inferencia por tesela de TerraMind + rama antes de cambiar el modelo "
        "desplegado | Requiere bajar el punto de control | Decisión de los autores |\n"
        "| Evaluar TerraMind + rama en `peru-test` y `peru-2017-test` (segundo uso, declararlo) "
        "| Una sola vez | Decisión de los autores |"
    ),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, HERE / "entregable_semana14.ipynb")
print("wrote", HERE / "entregable_semana14.ipynb")
