"""Figures of the final course report (docs/informe_final/), in Spanish.

    .venv/bin/python scripts/figures/fig_informe_final.py   → docs/informe_final/informe/figuras/fig_s14_*.pdf

The four figures are the ones of the week-14 notebook (docs/entregable_semana14/), drawn again
without the "Figura N." title inside the image, because the report numbers its own figures. They
read only the committed slice reports docs/figs/sprint13/*_report.csv (rows with
chips == "todos los recortes"): nothing is trained and no test split is read.

1. fig_s14_global.pdf: global water IoU on peru-dev of the six same-pod configurations.
2. fig_s14_segmentos.pdf: reference → variant per slice.
3. fig_s14_vs_unet.pdf: difference against the same-pod U-Net, with the chip-bootstrap 95 % CI.
4. fig_s14_etiquetas.pdf: IoU on chips with ok and with doubtful labels.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "docs" / "figs" / "sprint13"
OUT = ROOT / "docs" / "informe_final" / "informe" / "figuras"

# Paul Tol palette (colour-blind safe), the same one as the thesis figures.
C = {"unet": "#4477AA", "terramind": "#EE6677", "prithvi": "#228833", "grey": "#BBBBBB", "ink": "#222222"}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#666666",
        "axes.grid": True,
        "axes.grid.axis": "x",
        "grid.color": "#E6E6E6",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)

SEG = {
    "Global": (("all", "all"), "iou"),
    "Franja del borde (1 px)": (("distance to water edge", "edge (≤1 px)"), "iou"),
    "Cuerpos < 1 ha (recall)": (("water body size", "<1 ha"), "recall"),
    "Bajo contraste": (("contrast", "low (-0.1 to 0.1)"), "iou"),
    "Lejos del borde": (("tolerant", "scored (≥1.5 px from edge)"), "iou"),
    "Etiqueta correcta": (("label quality", "ok"), "iou"),
    "Etiqueta dudosa": (("label quality", "doubtful"), "iou"),
}

# (name, report, side, colour, is it a variant?)
CONFIGS = [
    ("U-Net", "m4", "ref", C["unet"], False),
    ("U-Net + índices (M4)", "m4", "var", C["unet"], True),
    ("TerraMind v1-B", "m2_terramind", "ref", C["terramind"], False),
    ("TerraMind v1-B + rama (M2)", "m2_terramind", "var", C["terramind"], True),
    ("Prithvi-EO-2.0", "m2_prithvi", "ref", C["prithvi"], False),
    ("Prithvi-EO-2.0 + rama (M2)", "m2_prithvi", "var", C["prithvi"], True),
]


def load(name):
    t = pd.read_csv(REP / f"{name}_report.csv")
    return t[t["chips"] == "todos los recortes"].set_index(["slice", "value"])


REPORTS = {
    n: load(n)
    for n in ["m4", "m2_terramind", "m2_prithvi", "fm_vs_unet_terramind", "fm_vs_unet_prithvi", "gap_terramind_ref"]
}


def value(r, side, seg):
    key, metric = SEG[seg]
    x = REPORTS[r].loc[key]
    return x[f"{side}_{metric}"], x[f"{side}_{metric}_std"]


def delta(r, seg):
    key, metric = SEG[seg]
    x = REPORTS[r].loc[key]
    return x[f"d_{metric}"], x[f"d_{metric}_lo"], x[f"d_{metric}_hi"]


def fig_global():
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    y = np.arange(len(CONFIGS))[::-1]
    for yi, (name, r, side, col, is_var) in zip(y, CONFIGS):
        m, s = value(r, side, "Global")
        ax.barh(yi, m, color=col, alpha=1.0 if is_var else 0.45, height=0.62, hatch="//" if is_var else None, edgecolor="white")
        ax.errorbar(m, yi, xerr=s, color=C["ink"], capsize=3, lw=1)
        ax.text(m + s + 0.0008, yi, f"{m:.4f}", va="center", fontsize=10, fontweight="bold" if name.startswith("TerraMind v1-B +") else "normal")
    unet = value("m4", "ref", "Global")[0]
    ax.axvline(unet, color=C["unet"], ls="--", lw=1.2)
    ax.text(unet, len(CONFIGS) - 0.35, "U-Net", color=C["unet"], ha="center", fontsize=9)
    ax.set_yticks(y, [c[0] for c in CONFIGS])
    ax.set_xlim(0.915, 0.952)
    ax.set_xlabel("IoU de agua en la validación peruana (media ± desv. est., 3 semillas)")
    fig.savefig(OUT / "fig_s14_global.pdf")
    plt.close(fig)


def fig_segmentos():
    segs = ["Franja del borde (1 px)", "Cuerpos < 1 ha (recall)", "Bajo contraste", "Lejos del borde"]
    pairs = [
        ("U-Net → + índices (M4)", "m4", C["unet"]),
        ("TerraMind → + rama (M2)", "m2_terramind", C["terramind"]),
        ("Prithvi → + rama (M2)", "m2_prithvi", C["prithvi"]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3), sharey=True)
    y = np.arange(len(pairs))[::-1]
    for ax, seg in zip(axes, segs):
        for yi, (_, r, col) in zip(y, pairs):
            a, _ = value(r, "ref", seg)
            b, _ = value(r, "var", seg)
            ax.annotate("", xy=(b, yi), xytext=(a, yi), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, mutation_scale=14))
            ax.scatter([a], [yi], s=55, color="white", edgecolor=col, lw=2, zorder=3)
            ax.scatter([b], [yi], s=55, color=col, zorder=3)
        ax.set_title(seg)
        if seg == "Lejos del borde":
            ax.set_xlim(0.90, 1.0)  # wide scale: the change is 0.002 or less
        else:
            lo, hi = ax.get_xlim()
            pad = (hi - lo) * 0.15
            ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-0.6, len(pairs) - 0.4)
    axes[0].set_yticks(y, [p[0] for p in pairs])
    fig.supxlabel("IoU (o recall)  ·  ○ referencia   ● variante", fontsize=10, y=-0.06)
    fig.savefig(OUT / "fig_s14_segmentos.pdf")
    plt.close(fig)


def fig_vs_unet():
    segs = ["Global", "Franja del borde (1 px)", "Cuerpos < 1 ha (recall)", "Bajo contraste", "Lejos del borde"]
    series = [
        ("TerraMind (sin rama)", "gap_terramind_ref", C["terramind"], 0.4, None),
        ("TerraMind + rama", "fm_vs_unet_terramind", C["terramind"], 1.0, "//"),
        ("Prithvi + rama", "fm_vs_unet_prithvi", C["prithvi"], 1.0, "//"),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    y = np.arange(len(segs))
    h = 0.25
    for i, (lab, r, col, alpha, hatch) in enumerate(series):
        d, lo, hi = map(np.array, zip(*[delta(r, s) for s in segs]))
        yy = y + (i - 1) * h
        ax.barh(yy, d, h * 0.92, color=col, alpha=alpha, hatch=hatch, edgecolor="white", label=lab)
        ax.errorbar(d, yy, xerr=[d - lo, hi - d], fmt="none", ecolor=C["ink"], capsize=2.5, lw=0.9)
    ax.axvline(0, color=C["ink"], lw=1)
    ax.set_yticks(y, segs)
    ax.invert_yaxis()
    ax.set_xlabel("Diferencia con la U-Net de la misma instancia (IC 95 %)")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "fig_s14_vs_unet.pdf")
    plt.close(fig)


def fig_etiquetas():
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    y = np.arange(len(CONFIGS))[::-1]
    for yi, (_, r, side, col, _) in zip(y, CONFIGS):
        ok, _ = value(r, side, "Etiqueta correcta")
        bad, _ = value(r, side, "Etiqueta dudosa")
        ax.plot([bad, ok], [yi, yi], color=C["grey"], lw=3, zorder=1)
        ax.scatter([bad], [yi], s=70, color="white", edgecolor=col, lw=2, zorder=2)
        ax.scatter([ok], [yi], s=70, color=col, zorder=2)
    ax.set_yticks(y, [c[0] for c in CONFIGS])
    ax.set_xlim(0.82, 0.97)
    ax.set_xlabel("IoU de agua en la validación peruana  ·  ○ recortes dudosos   ● recortes con etiqueta correcta")
    fig.savefig(OUT / "fig_s14_etiquetas.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_global()
    fig_segmentos()
    fig_vs_unet()
    fig_etiquetas()
    # Check against the week-14 write-up (docs/METHODS_NOTES.md, 2026-12-18).
    got = [round(float(value(r, side, "Global")[0]), 4) for _, r, side, _, _ in CONFIGS]
    assert got == [0.9389, 0.9383, 0.9287, 0.9459, 0.9218, 0.9389], got
    print("ok:", ", ".join(f"{g:.4f}" for g in got))
