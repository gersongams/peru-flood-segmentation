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
        "# Entregable semana 14\n\n"
        "## Resultados finales reproducibles\n\n"
        "---\n\n"
        "**Proyecto de tesis**\n\n"
        "Segmentación de áreas inundadas en imágenes Sentinel-2 del Perú con modelos "
        "fundacionales geoespaciales.\n\n"
        "Maestría en Ciencias con mención en Inteligencia Artificial, UNI.\n\n"
        "**Autores**\n\n"
        "Gerson Andre Garrido Mansilla · Renzo Elvis Cerron Tome"
    ),
    md(
        "## En una frase\n\n"
        "> Darle a los modelos fundacionales una rama a resolución completa (M2) corrige sus "
        "errores en los bordes del agua, y con ella **TerraMind supera a la U-Net**."
    ),
    md(
        "## Tres resultados clave\n\n"
        "**1. M2 se adopta.**\n\n"
        "La rama a resolución completa sube el IoU de TerraMind y de Prithvi en **+0.017**.\n\n"
        "&nbsp;\n\n"
        "**2. M4 no se adopta.**\n\n"
        "Agregar los índices MNDWI y NDWI como canales de la U-Net no cambia el resultado.\n\n"
        "&nbsp;\n\n"
        "**3. Nueva mejor configuración.**\n\n"
        "TerraMind v1-B + rama: **0.9459 ± 0.0014** de IoU en `peru-dev`, frente a 0.9389 ± 0.0007 "
        "de la U-Net entrenada en la misma instancia."
    ),
    md(
        "## Cómo leer este cuaderno\n\n"
        "- Todas las cifras son **IoU de agua** (o *recall*) en `peru-dev`, la partición de "
        "validación: 174 recortes del ciclón Yaku (2023).\n\n"
        "- Cada valor es la **media ± desviación estándar de 3 semillas**.\n\n"
        "- Los intervalos son **IC 95 %** por *bootstrap* de recortes.\n\n"
        "- El cuaderno **no entrena nada** y **no lee las particiones de prueba**. Solo lee los "
        "reportes guardados en `docs/figs/sprint13/`.\n\n"
        "- Diseño completo del experimento: "
        "[`sprint13_ablacion_slicing.md`](../sprint13_ablacion_slicing.md)."
    ),
]

# ---------------------------------------------------------------- setup
cells += [
    md("## 0. Preparación"),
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
        "Primero, la vista general: el IoU de agua de las seis configuraciones del sprint.\n\n"
        "Las seis se entrenaron **en la misma instancia**, con el mismo código y los mismos datos. "
        "Solo cambia un componente entre cada referencia y su variante."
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
        "ax.set_title('La rama M2 lleva a TerraMind por encima de la U-Net')\n"
        "fig.savefig(FIGS / 'fig1_global.png')\n"
        "plt.show()"
    ),
    md(
        "**Qué se ve.**\n\n"
        "- Sin la rama, los dos modelos fundacionales quedan **por debajo** de la U-Net.\n\n"
        "- Con la rama, **TerraMind la supera** (+0.0070, IC 95 % [+0.0043; +0.0104]) y "
        "**Prithvi la iguala**.\n\n"
        "- Los índices (M4) **no cambian** la U-Net.\n\n"
        "*Nota:* el eje está recortado para que se vean las diferencias."
    ),
]

# ---------------------------------------------------------------- 2. dónde
cells += [
    md(
        "## 2. ¿Dónde está la mejora?\n\n"
        "El IoU global esconde dónde cambia cada modelo. Por eso se separa el resultado por "
        "**segmentos** definidos antes de correr (`src/floodseg/slices.py`).\n\n"
        "| Segmento | Qué mide |\n"
        "|---|---|\n"
        "| Franja del borde (1 px) | IoU en la franja de un píxel alrededor del borde del agua |\n"
        "| Cuerpos < 1 ha | *Recall* del agua en cuerpos menores de una hectárea |\n"
        "| Bajo contraste | IoU donde el NDWI está entre −0.1 y 0.1 (agua turbia o somera) |\n"
        "| Lejos del borde | IoU solo en píxeles a 1.5 px o más del borde (control) |\n\n"
        "En la figura, cada flecha va **de la referencia a su variante**."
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
        "fig.suptitle('La rama mejora bordes y cuerpos pequeños; lejos del borde casi no cambia',\n"
        "             fontsize=13, fontweight='bold', y=1.04)\n"
        "fig.supxlabel('IoU (o recall)  ·  ○ referencia   ● variante', fontsize=10, y=-0.04)\n"
        "fig.savefig(FIGS / 'fig2_segmentos.png')\n"
        "plt.show()"
    ),
    md(
        "**Qué se ve.**\n\n"
        "- **Franja del borde:** +0.107 de IoU en TerraMind y +0.112 en Prithvi.\n\n"
        "- **Cuerpos < 1 ha:** el *recall* sube +0.197 y +0.194.\n\n"
        "- **Lejos del borde:** casi no hay cambio (+0.0006 en TerraMind y −0.0019 en Prithvi). Es "
        "el control: si la rama solo agregara capacidad, también mejoraría aquí.\n\n"
        "- *Nota:* el panel «Lejos del borde» usa una escala más amplia (0.90 a 1.0) para no "
        "exagerar cambios de 0.002.\n\n"
        "- **M4** apenas se mueve en todos los segmentos, incluido el de bajo contraste, que era su "
        "objetivo."
    ),
    md("### Tabla de efectos con su intervalo de confianza"),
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
        "## 3. ¿Por qué la U-Net iba adelante?\n\n"
        "Antes del sprint, la U-Net era el mejor modelo. Esta figura compara cada modelo "
        "fundacional **contra la U-Net**, segmento por segmento.\n\n"
        "- Barras a la **izquierda** del cero: el modelo pierde frente a la U-Net.\n\n"
        "- Barras a la **derecha**: el modelo gana.\n\n"
        "Esta comparación es descriptiva: son modelos distintos."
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
        "ax.set_title('La desventaja frente a la U-Net estaba en los bordes, no en el codificador')\n"
        "ax.legend(loc='lower right')\n"
        "fig.savefig(FIGS / 'fig3_vs_unet.png')\n"
        "plt.show()"
    ),
    md(
        "**Qué se ve.**\n\n"
        "- **Sin la rama**, TerraMind pierde frente a la U-Net en la franja del borde (−0.056) y en "
        "los cuerpos pequeños (−0.082).\n\n"
        "- **Lejos del borde**, TerraMind y la U-Net son iguales.\n\n"
        "- **Con la rama**, la brecha se invierte.\n\n"
        "**Conclusión:** la ventaja de la U-Net venía de su **resolución de salida**, no de su "
        "codificador."
    ),
]

# ---------------------------------------------------------------- 4. etiquetas
cells += [
    md(
        "## 4. El techo que ponen las etiquetas\n\n"
        "Una parte de los recortes de `peru-dev` tiene etiquetas dudosas: la regla de "
        "[`peru_doubtful_chips.md`](../peru_doubtful_chips.md) marca un desacuerdo claro entre "
        "la etiqueta y el índice de agua MNDWI. La regla **no usa ningún modelo**.\n\n"
        "¿Cuánto cambia el IoU entre recortes con etiqueta correcta y recortes dudosos?"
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
        "ax.set_title('Todos los modelos caen casi lo mismo en los recortes con etiqueta dudosa')\n"
        "fig.savefig(FIGS / 'fig4_etiquetas.png')\n"
        "plt.show()"
    ),
    md(
        "**Qué se ve.**\n\n"
        "- En los recortes dudosos, **todos** los modelos quedan entre **0.843 y 0.859**.\n\n"
        "- En los recortes con etiqueta correcta, entre **0.934 y 0.951**.\n\n"
        "- La caída es parecida para todos (entre 0.08 y 0.10). Apunta a un efecto de los datos, "
        "no del modelo.\n\n"
        "**Lectura:** parte del error medido es error de la etiqueta. El IoU de `peru-dev` "
        "subestima un poco a todos los modelos por igual.\n\n"
        "*Este segmento es descriptivo: no se registró antes como criterio de decisión.*"
    ),
]

# ---------------------------------------------------------------- 5. tabla completa
cells += [
    md(
        "## 5. Tabla final completa\n\n"
        "Todas las configuraciones y todos los segmentos, para consulta. Media ± desviación "
        "estándar de 3 semillas."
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
        "**1. M2 funciona y explica la diferencia principal entre modelos.**\n\n"
        "La rama a resolución completa corrige los bordes y los cuerpos pequeños. Lejos del "
        "borde casi no cambia.\n\n"
        "&nbsp;\n\n"
        "**2. TerraMind v1-B + rama es la mejor configuración en `peru-dev`.**\n\n"
        "0.9459 ± 0.0014, por encima de la U-Net de la misma instancia.\n\n"
        "&nbsp;\n\n"
        "**3. M4 no aporta.**\n\n"
        "Los índices de agua como canales no ayudan a la U-Net. Es un resultado negativo, "
        "coherente con la semana 5.\n\n"
        "&nbsp;\n\n"
        "**4. Las etiquetas ponen un techo.**\n\n"
        "En los recortes dudosos todos los modelos caen a ≈ 0.85.\n\n"
        "&nbsp;\n\n"
        "**5. Umbral de ruido.**\n\n"
        "Repetir la misma corrida cambia el IoU hasta en 0.0047 "
        "([`m1_hallazgos.md`](../m1_hallazgos.md)). Diferencias menores no se leen como mejora."
    ),
]

# ---------------------------------------------------------------- 7. tarjetas y mejoras
cells += [
    md(
        "## 7. Tarjetas de modelo y de datos\n\n"
        "El curso pide para la semana 14 las tarjetas finales, con sesgos y limitaciones.\n\n"
        "- [**Tarjeta de modelo**](model_card.md): la U-Net desplegada y TerraMind + rama.\n\n"
        "- [**Tarjeta de datos**](data_card.md): el conjunto del Perú (UNOSAT 2023 y EMS 2017)."
    ),
    md(
        "## 8. Mejoras en curso\n\n"
        "Esta sección se actualiza en la rama `entregable-semana-14`.\n\n"
        "| Mejora | Costo | Estado |\n"
        "|---|---|---|\n"
        "| Tablas y figuras finales reproducibles (este cuaderno) | Ninguno | ✅ Hecho |\n"
        "| Tarjeta de modelo final | Ninguno | ✅ Hecho |\n"
        "| Tarjeta de datos final | Ninguno | ✅ Hecho |\n"
        "| Control \"rama sola\" (la CNN sin el modelo fundacional) | RunPod, ≈ 3 corridas | ⏳ Decisión de los autores |\n"
        "| Tiempo por tesela de TerraMind + rama | Bajar el punto de control | ⏳ Decisión de los autores |\n"
        "| Evaluar TerraMind + rama en prueba (segundo uso, declararlo) | Una sola vez | ⏳ Decisión de los autores |"
    ),
]

nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, HERE / "entregable_semana14.ipynb")
print("wrote", HERE / "entregable_semana14.ipynb")
