"""Figures for the sprint-13 course write-up (docs/sprint13_ablacion_slicing.md), in Spanish.

    uv run python scripts/figures/fig_sprint13.py   → docs/figs/sprint13/*.png

1. fig_segmentos_error.png: water IoU / recall per error slice and model, transcribed from
   docs/failure_analysis_dev.md (Peru-only models, 3 seeds, mean ± std).
2. fig_ejemplo_segmentos.png: one real peru-dev chip with its slices (floodseg.slices).
3. fig_resolucion_m2.png: feature resolution through the decoder (U-Net, foundation model,
   foundation model + M2 branch); read from TerraTorch 1.2.13 code, not measured.
4. fig_flujo_experimento.png: what each RunPod run does.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

from floodseg.slices import SLICES, label_quality, pixel_codes  # noqa: E402

ROOT = style.ROOT
OUT = ROOT / "docs" / "figs" / "sprint13"
DATA = ROOT / "data" / "peru" / "unosat2023"
MODELS = ["unet", "terramind_v1_base", "prithvi_eo_v2_300"]

# docs/failure_analysis_dev.md (Finding 1, water-body table, Finding 2); mean, std over 3 seeds.
SLICE_VALUES = {
    "Franja de 1 px en el borde\n(IoU; 2.9 % de los píxeles)": {
        "unet": (0.740, 0.007), "terramind_v1_base": (0.667, 0.007), "prithvi_eo_v2_300": (0.631, 0.009)},
    "Cuerpos de agua < 1 ha\n(recall)": {
        "unet": (0.5796, 0.0419), "terramind_v1_base": (0.4601, 0.0296), "prithvi_eo_v2_300": (0.4489, 0.0157)},
    "Agua de bajo contraste,\nNDWI entre −0.1 y 0.1 (IoU)": {
        "unet": (0.531, 0.007), "terramind_v1_base": (0.474, 0.016), "prithvi_eo_v2_300": (0.452, 0.006)},
    "Todos los píxeles\n(IoU global, referencia)": {
        "unet": (0.9415, 0.0019), "terramind_v1_base": (0.9265, 0.0025), "prithvi_eo_v2_300": (0.9218, 0.0007)},
}


def fig_segmentos() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(style.TEXT_WIDTH * 1.25, 2.4), sharey=True)
    for ax, (title, vals) in zip(axes, SLICE_VALUES.items()):
        for i, m in enumerate(MODELS):
            mean, sd = vals[m]
            ax.bar(i, mean, width=0.7, color=style.MODEL[m], yerr=sd, capsize=2,
                   error_kw={"elinewidth": 0.7, "ecolor": style.INK})
            ax.text(i, mean + sd + 0.02, f"{mean:.2f}", ha="center", va="bottom", fontsize=6.5, color=style.INK)
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks([])
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("IoU o recall en peru-dev")
    handles = [Patch(color=style.MODEL[m], label=style.MODEL_NAME[m]) for m in MODELS]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Dónde se concentra el error (media ± desv. est., 3 semillas)", fontsize=9, y=1.13)
    fig.savefig(OUT / "fig_segmentos_error.png", dpi=200)
    plt.close(fig)


def stretch(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, [2, 98])
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def fig_ejemplo(stem: str = "2023-03-22_E542720_N9344000") -> None:
    with rasterio.open(DATA / "s2" / f"{stem}.tif") as src:
        s2 = src.read()
    with rasterio.open(DATA / "label" / f"{stem}.tif") as src:
        y = src.read(1)
    codes = pixel_codes(stem, y, s2, label_quality())
    rgb = np.dstack([stretch(s2[i].astype(float)) for i in (11, 7, 3)])  # B11, B08, B04 false colour
    # label: 0 dry, 1 water, 2 ignored
    lab = np.where(y == -1, 2, y)
    # slice map: 0 background, 1 other water, 2 low-contrast water, 3 body < 1 ha, 4 edge band
    sm = np.zeros(y.shape, np.uint8)
    water = y == 1
    sm[water] = 1
    sm[water & (codes["contrast"] == SLICES["contrast"].index("low (-0.1 to 0.1)"))] = 2
    sm[(y != -1) & (codes["distance to water edge"] == 0)] = 4
    sm[water & (codes["water body size"] == SLICES["water body size"].index("<1 ha"))] = 3  # on top: tiny bodies are mostly edge
    fig, axes = plt.subplots(1, 3, figsize=(style.TEXT_WIDTH * 1.25, 3.0))
    axes[0].imshow(rgb)
    axes[0].set_title("Imagen Sentinel-2 (falso color\nB11-B08-B04; el agua se ve oscura o cian)")
    axes[1].imshow(lab, cmap=ListedColormap(["#F2EFE6", style.TP, style.IGNORE]), vmin=0, vmax=2, interpolation="nearest")
    axes[1].set_title("Etiqueta UNOSAT\n(azul = agua)")
    cols = ["#F2EFE6", "#9EC3E6", "#CCBB44", "#AA3377", "#EE6677"]
    axes[2].imshow(sm, cmap=ListedColormap(cols), vmin=0, vmax=4, interpolation="nearest")
    axes[2].set_title("Segmentos usados en el análisis")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(style.LIGHT)
    names = ["Seco", "Agua (resto)", "Agua de bajo contraste", "Cuerpo de agua < 1 ha", "Franja de 1 px del borde"]
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(cols, names)], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 0.1))
    fig.suptitle(f"Recorte de peru-dev {stem} (5.12 × 5.12 km)", fontsize=9, y=1.0)
    fig.savefig(OUT / "fig_ejemplo_segmentos.png", dpi=200)
    plt.close(fig)


def box(ax, x, y, w, h, text, fc, ec=None, fs=7, tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc,
                                ec=ec or fc, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc or style.INK)


def arrow(ax, x0, y0, x1, y1, color=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.8,
                                 color=color or style.GREY))


def fig_resolucion() -> None:
    """Rows: models. Columns: resolution levels 1/32 … 1/1 where the decoder produces features."""
    levels = ["1/32", "1/16", "1/8", "1/4", "1/2", "1/1"]
    rows = [
        ("U-Net (ResNet-34)\nreferencia del proyecto", [1, 1, 1, 1, 1, 1], None),
        ("TerraMind / Prithvi\n(como en octubre)", [1, 1, 1, 1, 0, 0], "×4 bilineal\n(sin aprender)"),
        ("TerraMind / Prithvi\n+ rama M2", [1, 1, 1, 1, 2, 2], None),
    ]
    fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH * 1.25, 3.0))
    ax.set_xlim(-2.9, 6.4)
    ax.set_ylim(-0.75, 3.55)
    ax.axis("off")
    for j, lv in enumerate(levels):
        ax.text(j + 0.4, 3.0, lv, ha="center", va="center", fontsize=7.5, color=style.GREY)
    ax.text(2.9, 3.42, "Resolución de los mapas de características del decodificador (respecto de la entrada)",
            ha="center", va="center", fontsize=7.5, color=style.GREY)
    for i, (name, kind, note) in enumerate(rows):
        yb = 2.0 - i * 1.05
        ax.text(-2.85, yb + 0.35, name, ha="left", va="center", fontsize=7.5, color=style.INK)
        for j, k in enumerate(kind):
            if k == 1:
                box(ax, j + 0.05, yb, 0.7, 0.7, "", "#4477AA" if i == 0 else "#EE6677")
            elif k == 2:
                box(ax, j + 0.05, yb, 0.7, 0.7, "rama", "#CCBB44", fs=6.5)
            else:
                box(ax, j + 0.05, yb, 0.7, 0.7, "", "#FFFFFF", ec=style.LIGHT)
            if j and kind[j] and kind[j - 1]:
                arrow(ax, j - 0.25, yb + 0.35, j + 0.05, yb + 0.35)
        if note:
            arrow(ax, 3.75, yb + 0.35, 5.75, yb + 0.35, color="#AA3377")
            ax.text(4.9, yb + 0.62, note, ha="center", va="bottom", fontsize=6.5, color="#AA3377")
    ax.text(-2.85, -0.55, "Cuadro lleno: el modelo forma mapas de características a esa resolución. Fuente: código de "
            "TerraTorch 1.2.13\n(UNetDecoder tras LearnedInterpolateToPyramidal); es una lectura del código, no una medición.",
            ha="left", va="center", fontsize=6.3, color=style.GREY)
    fig.savefig(OUT / "fig_resolucion_m2.png", dpi=200)
    plt.close(fig)


def fig_flujo() -> None:
    fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH * 1.25, 2.2))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 2.3)
    ax.axis("off")
    steps = [
        ("Entrenar\n(peru-train;\nmejor época con\nperu-dev)", "#DDE7F3"),
        ("Predecir\nperu-dev\n(174 recortes)", "#DDE7F3"),
        ("Contar aciertos\ny errores por\nrecorte y segmento", "#DDE7F3"),
        ("Comparar con la\nreferencia\n(IC 95 % bootstrap)", "#F6EDC8"),
        ("Decidir con el\nIoU global;\nexplicar con\nsegmentos", "#F6EDC8"),
    ]
    for i, (t, c) in enumerate(steps):
        x = 0.1 + i * 2.1
        box(ax, x, 0.55, 1.75, 1.25, t, c, fs=6.8)
        if i:
            arrow(ax, x - 0.33, 1.17, x - 0.02, 1.17)
    ax.text(0.1 + 1.0 * 2.1 + 0.9, 2.12, "En RunPod, para cada una de las 18 corridas", ha="center", fontsize=7.3,
            color=style.GREY)
    ax.text(0.1 + 3.5 * 2.1 + 0.9, 2.12, "En la Mac, con los CSV", ha="center", fontsize=7.3, color=style.GREY)
    ax.plot([0.1, 6.05], [1.95, 1.95], color="#4477AA", lw=1)
    ax.plot([6.4, 10.45], [1.95, 1.95], color="#CCBB44", lw=1.2)
    ax.text(5.3, 0.18, "Solo viajan los conteos (CSV pequeños); las predicciones quedan en la instancia.",
            ha="center", fontsize=6.5, color=style.GREY)
    fig.savefig(OUT / "fig_flujo_experimento.png", dpi=200)
    plt.close(fig)


def fig_resultados() -> None:
    """Six configurations of sprint 13 on four slices, from the slice reports (same pod, 3 seeds).
    Sources: docs/figs/sprint13/{m4,m2_terramind,m2_prithvi}_report.csv (all chips)."""
    import pandas as pd

    def rows(name):
        t = pd.read_csv(OUT / f"{name}_report.csv")
        return t[t.chips == "todos los recortes"]

    m4, tm, pr = rows("m4"), rows("m2_terramind"), rows("m2_prithvi")
    configs = [  # (label, table, side, colour, hatch)
        ("U-Net", m4, "ref", style.MODEL["unet"], None),
        ("U-Net + índices (M4)", m4, "var", style.MODEL["unet"], "//"),
        ("TerraMind", tm, "ref", style.MODEL["terramind_v1_base"], None),
        ("TerraMind + rama (M2)", tm, "var", style.MODEL["terramind_v1_base"], "//"),
        ("Prithvi", pr, "ref", style.MODEL["prithvi_eo_v2_300"], None),
        ("Prithvi + rama (M2)", pr, "var", style.MODEL["prithvi_eo_v2_300"], "//"),
    ]
    panels = [
        ("Todos los píxeles\n(IoU global; decide)", "all", "all", "iou"),
        ("Franja de 1 px del borde\n(IoU)", "distance to water edge", "edge (≤1 px)", "iou"),
        ("Cuerpos de agua < 1 ha\n(recall)", "water body size", "<1 ha", "recall"),
        ("A ≥ 1.5 px del borde\n(IoU tolerante)", "tolerant", "scored (≥1.5 px from edge)", "iou"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(style.TEXT_WIDTH * 1.3, 2.8))
    for ax, (title, s, v, m) in zip(axes, panels):
        vals = []
        for i, (lab, t, side, col, hatch) in enumerate(configs):
            r = t[(t.slice == s) & (t.value == v)].iloc[0]
            mean, sd = r[f"{side}_{m}"], r[f"{side}_{m}_std"]
            vals.append(mean - sd)
            ax.bar(i, mean, width=0.75, color=col, hatch=hatch, edgecolor="white", linewidth=0.5,
                   yerr=sd, capsize=1.5, error_kw={"elinewidth": 0.6, "ecolor": style.INK})
            ax.text(i, mean + sd, f"{mean:.3f}", ha="center", va="bottom", fontsize=5.3, rotation=90)
        lo = max(0.0, min(vals) - 0.08)
        hi = max(t[(t.slice == s) & (t.value == v)].iloc[0][f"var_{m}"] for _, t, *_ in configs[1::2])
        ax.set_ylim(lo, min(1.0, max(hi, max(vals)) + 0.09))
        ax.set_title(title, fontsize=7.3)
        ax.set_xticks([])
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    handles = [Patch(facecolor=c, hatch=h, edgecolor="white", label=l) for l, _, _, c, h in configs]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=6.8)
    fig.suptitle("Sprint 13 en peru-dev: referencia y variante de cada modelo (misma instancia, 3 semillas; "
                 "media ± desv. est.; ejes recortados)", fontsize=8, y=1.04)
    fig.savefig(OUT / "fig_resultados_sprint13.png", dpi=200)
    plt.close(fig)


def main() -> None:
    style.apply()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_segmentos()
    fig_ejemplo()
    fig_resolucion()
    fig_flujo()
    fig_resultados()
    print(f"wrote {sorted(p.name for p in OUT.glob('*.png'))}")


if __name__ == "__main__":
    main()
