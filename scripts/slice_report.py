"""Reference-vs-variant slice report on `peru-dev` (sprint 13, spec `slice-evaluation`).

Input: slice-count CSVs of scripts/slice_counts.py, one per run, for a reference group and a
variant group (3 seeds each). For every slice value:
- IoU, recall, precision and FPR, pooled over chips per run, then mean ± std over runs (ddof 1);
- Δ = variant mean − reference mean for IoU and recall, with a 95 % chip-bootstrap CI.

Bootstrap: 2,000 resamples of the dev chips with replacement (numpy seed 0). Each resample uses
the same chips for both groups; counts are pooled per run, the metric is averaged over the group's
runs, and the group means are subtracted. Seeds are not paired across groups.

The whole table is repeated without the chips flagged `doubtful` in docs/peru_doubtful_chips.md.
Global IoU decides adoption (rule of spec `sprint-ablations`); slices only explain.

    uv run python scripts/slice_report.py --experiment m4 \
        --ref outputs/sprint13/counts/ref_unet_seed{0,1,2}.csv \
        --var outputs/sprint13/counts/unet_indices_seed{0,1,2}.csv --out outputs/sprint13/report/m4
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RUN_TO_RUN = 0.0047  # M1: same configuration and seed, repeated (docs/m1_hallazgos.md, point 5)
N_BOOT = 2000

DECISION = ("all", "all", "iou")
# (slice, value, metric) declared before any result (METHODS_NOTES 2026-12-11)
EXPLANATORY = {
    "m4": [
        ("contrast", "low (-0.1 to 0.1)", "iou"),
        ("water NDWI", "< -0.1", "recall"),
        ("water NDWI", "-0.1-0", "recall"),
        ("water NDWI", "0-0.1", "recall"),
        ("water NDWI", "0.1-0.3", "recall"),
    ],
    "m2": [
        ("distance to water edge", "edge (≤1 px)", "iou"),
        ("water body size", "<1 ha", "recall"),
        ("tolerant", "scored (≥1.5 px from edge)", "iou"),
        ("distance to water edge", ">10 px", "iou"),
    ],
}
# October values (docs/failure_analysis_dev.md) for the reference check: global, edge band, low contrast
OCTOBER = {
    "unet": (0.9415, 0.740, 0.531),
    "terramind_v1_base": (0.9265, 0.667, 0.474),
    "prithvi_eo_v2_300": (0.9218, 0.631, 0.452),
}


def load(paths: list[Path]) -> tuple[np.ndarray, list[str], list[tuple[str, str]], list[str]]:
    """counts[run, chip, key, 4] with keys = (slice, value) pairs present in any file."""
    dfs = [pd.read_csv(p) for p in paths]
    df = pd.concat(dfs)
    runs = [d.run.iloc[0] for d in dfs]
    chips = sorted(df.chip.unique())
    keys = sorted(set(zip(df["slice"], df["value"])))
    ci = {c: i for i, c in enumerate(chips)}
    ki = {k: i for i, k in enumerate(keys)}
    a = np.zeros((len(runs), len(chips), len(keys), 4), np.int64)
    for r, d in enumerate(dfs):
        a[r, d.chip.map(ci).to_numpy(), [ki[k] for k in zip(d["slice"], d["value"])]] = d[["tp", "fp", "fn", "tn"]].to_numpy()
    return a, chips, keys, runs


def metrics(c: np.ndarray) -> dict[str, np.ndarray]:
    """c[..., 4] pooled counts → metric arrays (NaN where undefined)."""
    tp, fp, fn, tn = (c[..., i].astype(float) for i in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"iou": tp / (tp + fp + fn), "recall": tp / (tp + fn), "precision": tp / (tp + fp), "fpr": fp / (fp + tn)}


def compare(ref: np.ndarray, var: np.ndarray, chip_mask: np.ndarray, rng_seed: int = 0) -> dict:
    """Group stats and bootstrap Δ over the chips in chip_mask. ref/var: [run, chip, key, 4]."""
    ref, var = ref[:, chip_mask], var[:, chip_mask]
    mr, mv = metrics(ref.sum(1)), metrics(var.sum(1))  # [run, key]
    rng = np.random.default_rng(rng_seed)
    n = ref.shape[1]
    boot = {m: np.empty((N_BOOT, ref.shape[2])) for m in ("iou", "recall")}
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        br, bv = metrics(np.einsum("c,rckx->rkx", w, ref)), metrics(np.einsum("c,rckx->rkx", w, var))
        for m in boot:
            boot[m][b] = np.nanmean(bv[m], 0) - np.nanmean(br[m], 0)
    return {"ref": mr, "var": mv, "boot": boot}


def table(res: dict, keys: list, role: dict) -> pd.DataFrame:
    rows = []
    for k, key in enumerate(keys):
        row = {"slice": key[0], "value": key[1], "role": role.get(key, "exploratory")}
        for g in ("ref", "var"):
            for m, v in res[g].items():
                row[f"{g}_{m}"] = np.nanmean(v[:, k])
                row[f"{g}_{m}_std"] = np.nanstd(v[:, k], ddof=1) if v.shape[0] > 1 else np.nan
        for m in ("iou", "recall"):
            row[f"d_{m}"] = row[f"var_{m}"] - row[f"ref_{m}"]
            lo, hi = np.nanpercentile(res["boot"][m][:, k], [2.5, 97.5]) if np.isfinite(res["boot"][m][:, k]).any() else (np.nan, np.nan)
            row[f"d_{m}_lo"], row[f"d_{m}_hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(m, s):
    return "—" if not np.isfinite(m) else f"{m:.4f}" if not np.isfinite(s) else f"{m:.4f} ± {s:.4f}"


def md_table(t: pd.DataFrame, title: str) -> list[str]:
    L = [f"### {title}", "", "| slice | value | role | ref IoU | var IoU | Δ IoU [95 % CI] | ref recall | var recall | Δ recall [95 % CI] |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        di = f"{r.d_iou:+.4f} [{r.d_iou_lo:+.4f}, {r.d_iou_hi:+.4f}]" if np.isfinite(r.d_iou) else "—"
        dr = f"{r.d_recall:+.4f} [{r.d_recall_lo:+.4f}, {r.d_recall_hi:+.4f}]" if np.isfinite(r.d_recall) else "—"
        L.append(f"| {r.slice} | {r.value} | {r.role} | {fmt(r.ref_iou, r.ref_iou_std)} | {fmt(r.var_iou, r.var_iou_std)} | {di} "
                 f"| {fmt(r.ref_recall, r.ref_recall_std)} | {fmt(r.var_recall, r.var_recall_std)} | {dr} |")
    return L + [""]


def figure(tabs: dict[str, pd.DataFrame], expl: list, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = [DECISION, *expl]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(items) + 1.3))
    for j, (name, t) in enumerate(tabs.items()):
        for i, (s, v, m) in enumerate(items):
            r = t[(t.slice == s) & (t.value == v)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = len(items) - 1 - i + (0.15 if j == 0 else -0.15)
            ax.errorbar(r[f"d_{m}"], y, xerr=[[r[f"d_{m}"] - r[f"d_{m}_lo"]], [r[f"d_{m}_hi"] - r[f"d_{m}"]]],
                        fmt="o" if j == 0 else "s", color="#1f77b4" if j == 0 else "#ff7f0e", capsize=3,
                        label=name if i == 0 else None)
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(range(len(items)), [f"{s}: {v} ({'IoU' if m == 'iou' else 'recall'})" for s, v, m in items][::-1], fontsize=8)
    ax.set_xlabel("Δ (variante − referencia), IC 95 % por bootstrap de recortes")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", choices=list(EXPLANATORY), required=True)
    ap.add_argument("--ref", type=Path, nargs="+", required=True)
    ap.add_argument("--var", type=Path, nargs="+", required=True)
    ap.add_argument("--ref-name", default="referencia")
    ap.add_argument("--var-name", default="variante")
    ap.add_argument("--check-ref", choices=list(OCTOBER), help="compare the reference with the October numbers")
    ap.add_argument("--no-decision", action="store_true", help="comparison of different models: no adoption line")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ref, chips_r, keys_r, runs_r = load(args.ref)
    var, chips_v, keys_v, runs_v = load(args.var)
    if chips_r != chips_v:
        raise SystemExit("reference and variant cover different chips")
    keys = sorted(set(keys_r) | set(keys_v))
    def align(a, ks):
        out = np.zeros(a.shape[:2] + (len(keys), 4), np.int64)
        out[:, :, [keys.index(k) for k in ks]] = a
        return out
    ref, var = align(ref, keys_r), align(var, keys_v)
    expl = EXPLANATORY[args.experiment]
    role = {DECISION[:2]: "decision" if not args.no_decision else "global", **{e[:2]: "explanatory" for e in expl}}

    k_q = keys.index(("label quality", "doubtful")) if ("label quality", "doubtful") in keys else None
    doubtful = ref[0, :, k_q].sum(-1) > 0 if k_q is not None else np.zeros(len(chips_r), bool)
    tabs = {}
    for name, mask in (("todos los recortes", np.ones(len(chips_r), bool)), ("sin recortes dudosos", ~doubtful)):
        tabs[name] = table(compare(ref, var, mask), keys, role)

    t = tabs["todos los recortes"]
    g = t[(t.slice == "all")].iloc[0]
    L = [f"# Slice report: {args.experiment} ({args.var_name} vs {args.ref_name})", "",
         f"Reference runs: {', '.join(runs_r)}. Variant runs: {', '.join(runs_v)}. Split: `peru-dev` "
         f"({len(chips_r)} chips; {int(doubtful.sum())} flagged doubtful). Prediction = logit > 0, labelled pixels only.",
         f"Δ CIs: {N_BOOT} chip-bootstrap resamples, seed 0. Mean ± std over runs (ddof 1).", ""]
    if not args.no_decision:
        thr = max(RUN_TO_RUN, 2 * max(g.ref_iou_std, g.var_iou_std))
        adopted = g.d_iou > thr
        L += ["## Decision (global dev water IoU)", "",
              f"Reference {fmt(g.ref_iou, g.ref_iou_std)}; variant {fmt(g.var_iou, g.var_iou_std)}; Δ {g.d_iou:+.4f} "
              f"[{g.d_iou_lo:+.4f}, {g.d_iou_hi:+.4f}]. Threshold max({RUN_TO_RUN}, 2 × {max(g.ref_iou_std, g.var_iou_std):.4f}) "
              f"= {thr:.4f}. **{'Adopted' if adopted else 'Not adopted'}.** Slices explain the result; they do not decide it.", ""]
    if args.check_ref:
        exp = OCTOBER[args.check_ref]
        got = (g.ref_iou,
               t[(t.slice == "distance to water edge") & (t.value == "edge (≤1 px)")].ref_iou.iloc[0],
               t[(t.slice == "contrast") & (t.value == "low (-0.1 to 0.1)")].ref_iou.iloc[0])
        L += ["## Reference check against October (docs/failure_analysis_dev.md)", "", "| quantity | October | now | flag |", "|---|---|---|---|"]
        for q, e, v in zip(("global IoU", "edge band IoU", "low-contrast IoU"), exp, got):
            L.append(f"| {q} | {e} | {v:.4f} | {'DIFF > 0.001' if abs(v - e) > 0.001 else 'ok'} |")
        L.append("")
    for name, tt in tabs.items():
        order = tt.role.map({"decision": 0, "global": 0, "explanatory": 1, "exploratory": 2})
        L += md_table(tt.assign(_o=order).sort_values(["_o", "slice", "value"]).drop(columns="_o"), f"Slices, {name}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(L))
    pd.concat([tt.assign(chips=name) for name, tt in tabs.items()]).to_csv(args.out / "report.csv", index=False)
    figure(tabs, expl, args.out / "slices_delta.png", f"{args.var_name} − {args.ref_name}")
    print("\n".join(L[:12]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
