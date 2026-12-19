"""Builds entregable_semana14.ipynb (course deliverable, week 14).

    uv run python docs/entregable_semana14/build_notebook.py
    uv run jupyter nbconvert --to notebook --execute --inplace docs/entregable_semana14/entregable_semana14.ipynb

Every number in the notebook is read from the slice reports committed in docs/figs/sprint13/
(copies of outputs/sprint13/report/, produced by scripts/slice_report.py on the sprint-13 runs).
Figures are written to docs/entregable_semana14/figs/.
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = []

# ---------------------------------------------------------------- portada
cells += [
    md(
        "# Entregable de la semana 14: resultados finales del sprint\n\n"
        "Segmentación de áreas inundadas en imágenes Sentinel-2 del Perú con modelos fundacionales "
        "geoespaciales. Maestría en Ciencias con mención en Inteligencia Artificial, UNI.\n\n"
        "Gerson Andre Garrido Mansilla y Renzo Elvis Cerron Tome"
    ),
    md(
        "## Resumen\n\n"
        "En el sprint de las semanas 13 y 14 se probaron dos cambios, cada uno con tres semillas y "
        "contra su propia referencia. El primero (M2) agrega a TerraMind v1-B y a Prithvi-EO-2.0 "
        "una rama convolucional que trabaja a resolución completa. El segundo (M4) agrega a la "
        "U-Net los índices MNDWI y NDWI como canales de entrada.\n\n"
        "M2 subió el IoU de agua de los dos modelos fundacionales en 0.017 y se adoptó. Con M4 no "
        "se detectó una diferencia, y no se adoptó.\n\n"
        "La configuración con mejor resultado en `peru-dev` pasó a ser TerraMind v1-B con la rama "
        "(0.9459 ± 0.0014). La U-Net entrenada en la misma instancia obtuvo 0.9389 ± 0.0007."
    ),
    md(
        "## Datos y alcance de este cuaderno\n\n"
        "Las cifras corresponden al IoU de agua (o al *recall*, donde se indica) en `peru-dev`, la "
        "partición de validación: 174 recortes del ciclón Yaku, de 2023. Cada valor es la media y "
        "la desviación estándar de tres semillas. Los intervalos de confianza del 95 % se "
        "obtuvieron por *bootstrap* de recortes.\n\n"
        "Aquí no se entrena ningún modelo ni se leen las particiones de prueba. El cuaderno solo "
        "lee los reportes por segmento guardados en `docs/figs/sprint13/`, de modo que puede "
        "ejecutarse en cualquier copia del repositorio. El diseño del experimento está en "
        "[`sprint13_ablacion_slicing.md`](../sprint13_ablacion_slicing.md)."
    ),
]

# ---------------------------------------------------------------- setup
cells += [
    md("## 0. Carga de los reportes"),
    code(
        "from pathlib import Path\n\n"
        "import matplotlib as mpl\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'pyproject.toml').exists())\n"
        "REP = ROOT / 'docs' / 'figs' / 'sprint13'\n"
        "FIGS = ROOT / 'docs' / 'entregable_semana14' / 'figs'\n"
        "FIGS.mkdir(exist_ok=True)\n\n"
        "# Paleta Paul Tol (apta para daltonismo), la misma de las figuras de la tesis.\n"
        "C = {'unet': '#4477AA', 'terramind': '#EE6677', 'prithvi': '#228833',\n"
        "     'grey': '#BBBBBB', 'ink': '#222222'}\n\n"
        "mpl.rcParams.update({\n"
        "    'font.family': 'sans-serif',\n"
        "    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],\n"
        "    'font.size': 11, 'axes.titlesize': 13, 'axes.titleweight': 'bold',\n"
        "    'axes.titlepad': 14, 'axes.labelsize': 11, 'axes.spines.top': False,\n"
        "    'axes.spines.right': False, 'axes.edgecolor': '#666666',\n"
        "    'axes.grid': True, 'axes.grid.axis': 'x', 'grid.color': '#E6E6E6',\n"
        "    'axes.axisbelow': True, 'legend.frameon': False, 'figure.dpi': 110,\n"
        "    'savefig.dpi': 200, 'savefig.bbox': 'tight',\n"
        "})\n\n"
        "def load(name):\n"
        "    t = pd.read_csv(REP / f'{name}_report.csv')\n"
        "    return t[t['chips'] == 'todos los recortes'].set_index(['slice', 'value'])\n\n"
        "rep = {n: load(n) for n in ['m4', 'm2_terramind', 'm2_prithvi', 'fm_vs_unet_terramind',\n"
        "                            'fm_vs_unet_prithvi', 'gap_terramind_ref']}\n\n"
        "SEG = {\n"
        "    'Global': (('all', 'all'), 'iou'),\n"
        "    'Franja del borde (1 px)': (('distance to water edge', 'edge (≤1 px)'), 'iou'),\n"
        "    'Cuerpos < 1 ha (recall)': (('water body size', '<1 ha'), 'recall'),\n"
        "    'Bajo contraste': (('contrast', 'low (-0.1 to 0.1)'), 'iou'),\n"
        "    'Lejos del borde': (('tolerant', 'scored (≥1.5 px from edge)'), 'iou'),\n"
        "    'Etiqueta correcta': (('label quality', 'ok'), 'iou'),\n"
        "    'Etiqueta dudosa': (('label quality', 'doubtful'), 'iou'),\n"
        "}\n\n"
        "# (nombre, reporte, lado, color, ¿variante?)\n"
        "CONFIGS = [\n"
        "    ('U-Net', 'm4', 'ref', C['unet'], False),\n"
        "    ('U-Net + índices (M4)', 'm4', 'var', C['unet'], True),\n"
        "    ('TerraMind v1-B', 'm2_terramind', 'ref', C['terramind'], False),\n"
        "    ('TerraMind v1-B + rama (M2)', 'm2_terramind', 'var', C['terramind'], True),\n"
        "    ('Prithvi-EO-2.0', 'm2_prithvi', 'ref', C['prithvi'], False),\n"
        "    ('Prithvi-EO-2.0 + rama (M2)', 'm2_prithvi', 'var', C['prithvi'], True),\n"
        "]\n\n"
        "def value(r, side, seg):\n"
        "    key, metric = SEG[seg]\n"
        "    x = rep[r].loc[key]\n"
        "    return x[f'{side}_{metric}'], x[f'{side}_{metric}_std']\n\n"
        "def delta(r, seg):\n"
        "    key, metric = SEG[seg]\n"
        "    x = rep[r].loc[key]\n"
        "    return x[f'd_{metric}'], x[f'd_{metric}_lo'], x[f'd_{metric}_hi']\n\n"
        "print('Reportes cargados:', ', '.join(rep))"
    ),
]

# ---------------------------------------------------------------- 1. global
cells += [
    md(
        "## 1. Resultado global\n\n"
        "Las seis configuraciones del sprint se entrenaron en la misma instancia, con el mismo "
        "código y los mismos datos. Entre cada referencia y su variante cambia un solo componente."
    ),
    code(
        "fig, ax = plt.subplots(figsize=(9, 4.2))\n"
        "names = [c[0] for c in CONFIGS]\n"
        "y = np.arange(len(CONFIGS))[::-1]\n"
        "for yi, (name, r, side, col, is_var) in zip(y, CONFIGS):\n"
        "    m, s = value(r, side, 'Global')\n"
        "    ax.barh(yi, m, color=col, alpha=1.0 if is_var else 0.45, height=0.62,\n"
        "            hatch='//' if is_var else None, edgecolor='white')\n"
        "    ax.errorbar(m, yi, xerr=s, color=C['ink'], capsize=3, lw=1)\n"
        "    ax.text(m + s + 0.0008, yi, f'{m:.4f}', va='center', fontsize=10,\n"
        "            fontweight='bold' if name.startswith('TerraMind v1-B +') else 'normal')\n"
        "unet = value('m4', 'ref', 'Global')[0]\n"
        "ax.axvline(unet, color=C['unet'], ls='--', lw=1.2)\n"
        "ax.text(unet, len(CONFIGS) - 0.35, 'U-Net', color=C['unet'], ha='center', fontsize=9)\n"
        "ax.set_yticks(y, names)\n"
        "ax.set_xlim(0.915, 0.952)\n"
        "ax.set_xlabel('IoU de agua en peru-dev (media ± desv. est., 3 semillas)')\n"
        "ax.set_title('Figura 1. IoU de agua en peru-dev por configuración')\n"
        "fig.savefig(FIGS / 'fig1_global.png')\n"
        "plt.show()"
    ),
    md(
        "Sin la rama, TerraMind y Prithvi quedan por debajo de la U-Net. Con la rama, TerraMind "
        "la supera por 0.0070 (IC 95 %: 0.0043 a 0.0104). En Prithvi con la rama, la diferencia "
        "con la U-Net no se distingue de cero.\n\n"
        "La U-Net con índices obtuvo prácticamente lo mismo que la U-Net sola.\n\n"
        "El eje horizontal está recortado para que las diferencias sean visibles."
    ),
]

# ---------------------------------------------------------------- 2. dónde
cells += [
    md(
        "## 2. Resultados por segmento\n\n"
        "El IoU global no muestra en qué zonas cambia cada modelo. Por eso el resultado se separó "
        "en segmentos, definidos antes de correr los experimentos (`src/floodseg/slices.py`).\n\n"
        "| Segmento | Qué mide |\n"
        "|---|---|\n"
        "| Franja del borde (1 px) | IoU en la franja de un píxel alrededor del borde del agua |\n"
        "| Cuerpos < 1 ha | *Recall* del agua en cuerpos menores de una hectárea |\n"
        "| Bajo contraste | IoU donde el NDWI está entre −0.1 y 0.1 (agua turbia o somera) |\n"
        "| Lejos del borde | IoU solo en píxeles a 1.5 px o más del borde (control) |\n\n"
        "En la figura 2, cada flecha parte del valor de la referencia (círculo vacío) y llega al "
        "de la variante (círculo lleno)."
    ),
    code(
        "segs = ['Franja del borde (1 px)', 'Cuerpos < 1 ha (recall)', 'Bajo contraste', 'Lejos del borde']\n"
        "pairs = [('U-Net → + índices (M4)', 'm4', C['unet']),\n"
        "         ('TerraMind → + rama (M2)', 'm2_terramind', C['terramind']),\n"
        "         ('Prithvi → + rama (M2)', 'm2_prithvi', C['prithvi'])]\n\n"
        "fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True)\n"
        "y = np.arange(len(pairs))[::-1]\n"
        "for ax, seg in zip(axes, segs):\n"
        "    for yi, (lab, r, col) in zip(y, pairs):\n"
        "        a, _ = value(r, 'ref', seg)\n"
        "        b, _ = value(r, 'var', seg)\n"
        "        ax.annotate('', xy=(b, yi), xytext=(a, yi),\n"
        "                    arrowprops=dict(arrowstyle='-|>', color=col, lw=2.2, mutation_scale=14))\n"
        "        ax.scatter([a], [yi], s=55, color='white', edgecolor=col, lw=2, zorder=3)\n"
        "        ax.scatter([b], [yi], s=55, color=col, zorder=3)\n"
        "    ax.set_title(seg, fontsize=11)\n"
        "    if seg == 'Lejos del borde':\n"
        "        ax.set_xlim(0.90, 1.0)  # escala amplia: el cambio es de 0.002 o menos\n"
        "    else:\n"
        "        lo, hi = ax.get_xlim(); pad = (hi - lo) * 0.15\n"
        "        ax.set_xlim(lo - pad, hi + pad)\n"
        "    ax.set_ylim(-0.6, len(pairs) - 0.4)\n"
        "axes[0].set_yticks(y, [p[0] for p in pairs])\n"
        "fig.suptitle('Figura 2. Cambio de cada variante respecto de su referencia, por segmento',\n"
        "             fontsize=13, fontweight='bold', y=1.04)\n"
        "fig.supxlabel('IoU (o recall)  ·  ○ referencia   ● variante', fontsize=10, y=-0.04)\n"
        "fig.savefig(FIGS / 'fig2_segmentos.png')\n"
        "plt.show()"
    ),
    md(
        "La rama tiene su efecto en la franja del borde y en los cuerpos de agua pequeños. En la "
        "franja, el IoU sube 0.107 en TerraMind y 0.112 en Prithvi. En los cuerpos menores de "
        "1 ha, el *recall* sube 0.197 y 0.194.\n\n"
        "Lejos del borde el cambio es mínimo: +0.0006 en TerraMind y −0.0019 en Prithvi. Este "
        "segmento funciona como control. Si la rama solo aportara más parámetros, se esperaría "
        "una mejora también aquí.\n\n"
        "M4 casi no se mueve en ningún segmento, ni siquiera en el de bajo contraste, que era el "
        "que buscaba mejorar.\n\n"
        "El panel de la derecha usa una escala más amplia (0.90 a 1.0) para no exagerar cambios "
        "de 0.002."
    ),
    md("La tabla siguiente da las mismas diferencias, con su intervalo de confianza del 95 %."),
    code(
        "COMPARISONS = [\n"
        "    ('M4: U-Net + índices − U-Net', 'm4'),\n"
        "    ('M2: TerraMind + rama − TerraMind', 'm2_terramind'),\n"
        "    ('M2: Prithvi + rama − Prithvi', 'm2_prithvi'),\n"
        "]\n"
        "rows = []\n"
        "for name, r in COMPARISONS:\n"
        "    row = {'Comparación': name}\n"
        "    for seg in ['Global'] + segs:\n"
        "        d, lo, hi = delta(r, seg)\n"
        "        row[seg] = f'{d:+.3f}  [{lo:+.3f}; {hi:+.3f}]'\n"
        "    rows.append(row)\n"
        "pd.DataFrame(rows).set_index('Comparación').style.set_properties(\n"
        "    **{'text-align': 'center', 'padding': '8px 14px'})"
    ),
]

# ---------------------------------------------------------------- 3. vs U-Net
cells += [
    md(
        "## 3. Comparación con la U-Net\n\n"
        "Antes de este sprint, la U-Net tenía el mejor IoU en `peru-dev`. La figura 3 resta a "
        "cada modelo fundacional el valor de la U-Net, segmento por segmento. Una barra a la "
        "izquierda del cero indica que el modelo queda por debajo de la U-Net.\n\n"
        "Se trata de una comparación descriptiva, porque son arquitecturas distintas."
    ),
    code(
        "segs3 = ['Global'] + segs\n"
        "series = [('TerraMind (sin rama)', 'gap_terramind_ref', C['terramind'], 0.4, None),\n"
        "          ('TerraMind + rama', 'fm_vs_unet_terramind', C['terramind'], 1.0, '//'),\n"
        "          ('Prithvi + rama', 'fm_vs_unet_prithvi', C['prithvi'], 1.0, '//')]\n"
        "fig, ax = plt.subplots(figsize=(10, 5.2))\n"
        "y = np.arange(len(segs3))\n"
        "h = 0.25\n"
        "for i, (lab, r, col, alpha, hatch) in enumerate(series):\n"
        "    d, lo, hi = map(np.array, zip(*[delta(r, s) for s in segs3]))\n"
        "    yy = y + (i - 1) * h\n"
        "    ax.barh(yy, d, h * 0.92, color=col, alpha=alpha, hatch=hatch, edgecolor='white', label=lab)\n"
        "    ax.errorbar(d, yy, xerr=[d - lo, hi - d], fmt='none', ecolor=C['ink'], capsize=2.5, lw=0.9)\n"
        "ax.axvline(0, color=C['ink'], lw=1)\n"
        "ax.set_yticks(y, segs3)\n"
        "ax.invert_yaxis()\n"
        "ax.set_xlabel('Diferencia con la U-Net de la misma instancia (IC 95 %)')\n"
        "ax.set_title('Figura 3. Diferencia con la U-Net de la misma instancia, por segmento')\n"
        "ax.legend(loc='lower right')\n"
        "fig.savefig(FIGS / 'fig3_vs_unet.png')\n"
        "plt.show()"
    ),
    md(
        "Sin la rama, TerraMind queda por debajo de la U-Net en la franja del borde (−0.056) y en "
        "los cuerpos pequeños (−0.082). Lejos del borde no se detectó una diferencia entre los "
        "dos. Con la rama, la diferencia cambia de signo en esos dos segmentos.\n\n"
        "Estos resultados indican que la ventaja de la U-Net en este proyecto venía de la "
        "resolución de su salida y no del codificador. Falta un control para confirmarlo: "
        "entrenar la rama sola, sin el modelo fundacional."
    ),
]

# ---------------------------------------------------------------- 4. etiquetas
cells += [
    md(
        "## 4. Efecto de la calidad de las etiquetas\n\n"
        "Algunos recortes de `peru-dev` tienen etiquetas dudosas. La regla de "
        "[`peru_doubtful_chips.md`](../peru_doubtful_chips.md) los marca cuando la etiqueta y el "
        "índice MNDWI discrepan con claridad; la regla no usa ningún modelo. La figura 4 compara "
        "el IoU de cada configuración en esos recortes y en los recortes con etiqueta correcta."
    ),
    code(
        "fig, ax = plt.subplots(figsize=(9, 4.2))\n"
        "y = np.arange(len(CONFIGS))[::-1]\n"
        "for yi, (name, r, side, col, is_var) in zip(y, CONFIGS):\n"
        "    ok, _ = value(r, side, 'Etiqueta correcta')\n"
        "    bad, _ = value(r, side, 'Etiqueta dudosa')\n"
        "    ax.plot([bad, ok], [yi, yi], color=C['grey'], lw=3, zorder=1)\n"
        "    ax.scatter([bad], [yi], s=70, color='white', edgecolor=col, lw=2, zorder=2)\n"
        "    ax.scatter([ok], [yi], s=70, color=col, zorder=2)\n"
        "ax.set_yticks(y, [c[0] for c in CONFIGS])\n"
        "ax.set_xlim(0.82, 0.97)\n"
        "ax.set_xlabel('IoU de agua en peru-dev  ·  ○ recortes dudosos   ● recortes con etiqueta correcta')\n"
        "ax.set_title('Figura 4. IoU de agua según la calidad de la etiqueta del recorte')\n"
        "fig.savefig(FIGS / 'fig4_etiquetas.png')\n"
        "plt.show()"
    ),
    md(
        "En los recortes con etiqueta correcta, el IoU va de 0.934 a 0.951. En los dudosos baja a "
        "valores entre 0.843 y 0.859, con una caída parecida en todas las configuraciones (de "
        "0.08 a 0.10).\n\n"
        "Que la caída no dependa del modelo sugiere que una parte del error medido proviene de la "
        "etiqueta. En ese caso, el IoU de `peru-dev` subestima a todos los modelos en una medida "
        "similar.\n\n"
        "Este segmento es descriptivo. No se registró de antemano como criterio de decisión."
    ),
]

# ---------------------------------------------------------------- 5. tabla completa
cells += [
    md(
        "## 5. Tabla final completa\n\n"
        "La tabla reúne todas las configuraciones y todos los segmentos. Cada celda es la media ± "
        "la desviación estándar de tres semillas. La misma tabla queda en `figs/tabla_final.csv`."
    ),
    code(
        "rows = []\n"
        "for name, r, side, _, _ in CONFIGS:\n"
        "    row = {'Configuración': name}\n"
        "    for seg in SEG:\n"
        "        m, s = value(r, side, seg)\n"
        "        row[seg] = f'{m:.4f} ± {s:.4f}'\n"
        "    rows.append(row)\n"
        "tabla = pd.DataFrame(rows).set_index('Configuración')\n"
        "tabla.to_csv(FIGS / 'tabla_final.csv')\n"
        "tabla.style.set_properties(**{'text-align': 'center', 'padding': '8px 14px'})"
    ),
]

# ---------------------------------------------------------------- 6. conclusiones
cells += [
    md(
        "## 6. Conclusiones\n\n"
        "La rama a resolución completa (M2) corrige buena parte de los errores de TerraMind y de "
        "Prithvi en los bordes del agua y en los cuerpos pequeños. Lejos del borde, el cambio es "
        "mínimo. Con ella, TerraMind v1-B obtuvo el mejor IoU de agua en `peru-dev`, "
        "0.9459 ± 0.0014.\n\n"
        "Los índices de agua como canales de entrada (M4) no mejoraron la U-Net. El resultado "
        "coincide con lo observado en la semana 5 con *gradient boosting*.\n\n"
        "En los recortes con etiqueta dudosa, todas las configuraciones bajan a alrededor de "
        "0.85. La calidad de las etiquetas limita lo que puede medirse con `peru-dev`.\n\n"
        "Por último, repetir una misma corrida cambió el IoU hasta en 0.0047 "
        "([`m1_hallazgos.md`](../m1_hallazgos.md)). Diferencias menores que esa cifra no se "
        "interpretan como mejoras."
    ),
]

# ---------------------------------------------------------------- 7. tarjetas y pendientes
cells += [
    md(
        "## 7. Tarjetas de modelo y de datos\n\n"
        "Para esta semana el curso pide también las tarjetas finales del modelo y de los datos, "
        "con sus sesgos y limitaciones. Están en esta misma carpeta: la "
        "[tarjeta de modelo](model_card.md), que cubre la U-Net desplegada y TerraMind con la "
        "rama, y la [tarjeta de datos](data_card.md) del conjunto del Perú."
    ),
    md(
        "## 8. Trabajo pendiente\n\n"
        "| Tarea | Requiere | Estado |\n"
        "|---|---|---|\n"
        "| Tablas y figuras finales (este cuaderno) | Nada | Terminado |\n"
        "| Tarjeta de modelo | Nada | Terminado |\n"
        "| Tarjeta de datos | Nada | Terminado |\n"
        "| Control de la rama sola, sin el modelo fundacional | Unas 3 corridas en RunPod | Por decidir |\n"
        "| Tiempo de inferencia por tesela de TerraMind con la rama | Descargar el punto de control | Por decidir |\n"
        "| Evaluación de TerraMind con la rama en las particiones de prueba | Declararla como segundo uso | Por decidir |"
    ),
]

nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, HERE / "entregable_semana14.ipynb")
print("wrote", HERE / "entregable_semana14.ipynb")
