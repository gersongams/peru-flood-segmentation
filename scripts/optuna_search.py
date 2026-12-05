"""Bayesian hyperparameter search on Peru data (sprint action M1, docs/plan_mejora_sprint.md §3.1).

Each trial is one `terratorch fit` process with the usual Peru-only command and three
overrides (learning rate, weight decay, batch size), so trials use the same training code as
every other run. This script reads the trial's `metrics.csv` while it trains, reports the dev
water IoU of each epoch to Optuna and stops the process when the pruner says so.

    uv run python scripts/optuna_search.py search --model unet --n-trials 20 --trainer cuda --out /root/outputs/m1
    uv run python scripts/optuna_search.py fixed  --model unet --name m0_seed0 --seed 0 --trainer cuda --out ...
    uv run python scripts/optuna_search.py confirm --model unet --top 3 --seeds 1 2 --trainer cuda --out ...
    uv run python scripts/optuna_search.py report --out outputs/m1

Sampler: TPE (seed 0). Pruner: median, active after 5 finished trials and 10 epochs.
All trials use seed 0 and select on `peru-dev` (val/IoU_Flood); no test split is read.
"""

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import optuna
from optuna.trial import TrialState

METRIC = "val/IoU_Flood"
POLL_SECONDS = 10

# Search space of the sprint plan (§3.1). `default` is the configuration used so far.
SPACES = {
    "unet": {
        "lr": (1e-5, 1e-3),
        "weight_decay": (1e-3, 0.3),
        "batch_size": [4, 8, 16],
        "default": {"lr": 1e-4, "weight_decay": 0.05, "batch_size": 8},
    },
    "terramind_v1_base": {
        "lr": (1e-5, 3e-4),
        "weight_decay": (1e-3, 0.1),
        "batch_size": [4, 8],
        # configs/terramind_v1_base.yaml sets no weight decay: AdamW's default (0.01) applies.
        "default": {"lr": 2e-5, "weight_decay": 0.01, "batch_size": 8},
    },
}


def read_epochs(metrics: Path) -> list[tuple[int, float]]:
    """(epoch, dev water IoU) for every validated epoch written so far."""
    if not metrics.exists():
        return []
    out = {}
    with metrics.open() as f:
        for row in csv.DictReader(f):
            value = row.get(METRIC)
            if value:
                out[int(row["epoch"])] = float(value)
    return sorted(out.items())


def fit_command(args, run_name: str, params: dict, seed: int) -> list[str]:
    return [
        "terratorch", "fit",
        "-c", f"configs/{args.model}.yaml",
        "-c", "configs/datasets/peru_unosat.yaml",
        "-c", f"configs/trainer/{args.trainer}.yaml",
        "--trainer.logger.init_args.save_dir", str(args.out / args.model),
        "--trainer.logger.init_args.version", run_name,
        "--trainer.logger.init_args.flush_logs_every_n_steps", "1",
        "--seed_everything", str(seed),
        "--optimizer.init_args.lr", repr(params["lr"]),
        "--optimizer.init_args.weight_decay", repr(params["weight_decay"]),
        "--data.init_args.batch_size", str(params["batch_size"]),
        *args.extra,
    ]  # fmt: skip


def run_fit(args, run_name: str, params: dict, seed: int, trial: optuna.Trial | None = None) -> dict:
    """Train one configuration. Returns state, best dev IoU, best epoch, epochs and minutes."""
    run_dir = args.out / args.model / "lightning_logs" / run_name
    log_dir = args.out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    if run_dir.exists():  # a half-finished attempt of the same run
        shutil.rmtree(run_dir)
    start = time.time()
    reported = -1
    pruned = False
    with (log_dir / f"{args.model}_{run_name}.log").open("w") as log:
        proc = subprocess.Popen(fit_command(args, run_name, params, seed), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            finished = proc.poll() is not None
            if trial is not None:
                for epoch, value in read_epochs(run_dir / "metrics.csv"):
                    if epoch > reported:
                        trial.report(value, epoch)
                        reported = epoch
                        if not finished and trial.should_prune():
                            pruned = True
                if pruned:
                    # The run is discarded, so it is stopped at once (with its data-loader workers).
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    break
            if finished:
                break
            time.sleep(POLL_SECONDS)
    epochs = read_epochs(run_dir / "metrics.csv")
    result = {
        "run": run_name,
        "model": args.model,
        "seed": seed,
        **params,
        "returncode": proc.returncode,
        "epochs": len(epochs),
        "minutes": round((time.time() - start) / 60, 1),
    }
    if pruned:
        result["state"] = "pruned"
    elif proc.returncode != 0 or not epochs:
        result["state"] = "failed"
    else:
        result["state"] = "complete"
    if epochs:
        best_epoch, best = max(epochs, key=lambda e: e[1])
        result.update(iou=best, best_epoch=best_epoch)
    # Keep only the best checkpoint of a finished run; a pruned or failed run keeps none.
    ckpts = run_dir / "checkpoints"
    if result["state"] == "complete":
        (ckpts / "last.ckpt").unlink(missing_ok=True)
        (run_dir / "done").touch()
    else:
        shutil.rmtree(ckpts, ignore_errors=True)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    with (args.out / "runs.jsonl").open("a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)
    return result


def open_study(args) -> optuna.Study:
    args.out.mkdir(parents=True, exist_ok=True)
    return optuna.create_study(
        study_name=f"m1_{args.model}",
        # Two search processes may share the study file, so SQLite waits for the lock.
        storage=optuna.storages.RDBStorage(
            f"sqlite:///{args.out}/optuna_{args.model}.db", engine_kwargs={"connect_args": {"timeout": 120}}
        ),
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=getattr(args, "sampler_seed", 0)),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=getattr(args, "startup_trials", 5), n_warmup_steps=getattr(args, "warmup_epochs", 10)
        ),
        load_if_exists=True,
    )


def search(args) -> None:
    space = SPACES[args.model]
    study = open_study(args)
    if args.reset_running:  # trials left over from an interrupted driver (no other worker running)
        for t in study.get_trials(states=(TrialState.RUNNING,)):
            study.tell(t.number, state=TrialState.FAIL)
    while True:
        started = study.get_trials(states=(TrialState.COMPLETE, TrialState.PRUNED, TrialState.RUNNING))
        if len(started) >= args.n_trials:
            break
        if args.deadline and time.time() > args.deadline:
            print("deadline reached: no new trial", flush=True)
            break
        trial = study.ask()
        params = {
            "lr": trial.suggest_float("lr", *space["lr"], log=True),
            "weight_decay": trial.suggest_float("weight_decay", *space["weight_decay"], log=True),
            "batch_size": trial.suggest_categorical("batch_size", space["batch_size"]),
        }
        result = run_fit(args, f"trial{trial.number:02d}", params, seed=0, trial=trial)
        for key in ("epochs", "best_epoch", "minutes", "run"):
            trial.set_user_attr(key, result.get(key))
        if result["state"] == "complete":
            study.tell(trial, result["iou"])
        elif result["state"] == "pruned":
            study.tell(trial, state=TrialState.PRUNED)
        else:
            study.tell(trial, state=TrialState.FAIL)
            if len(study.get_trials(states=(TrialState.FAIL,))) > args.n_trials:
                sys.exit("too many failed trials")


def fixed(args) -> None:
    params = dict(SPACES[args.model]["default"])
    for key in ("lr", "weight_decay", "batch_size"):
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)
    result = run_fit(args, args.name, params, seed=args.seed)
    sys.exit(0 if result["state"] == "complete" else 1)


def confirm(args) -> None:
    """Repeat the best finished trials with other seeds (the trial itself is seed 0)."""
    study = open_study(args)
    done = sorted(study.get_trials(states=(TrialState.COMPLETE,)), key=lambda t: -t.value)
    if args.drop_other_checkpoints:  # keep the weights of the repeated configurations only
        for t in done[args.top :]:
            shutil.rmtree(args.out / args.model / "lightning_logs" / f"trial{t.number:02d}" / "checkpoints", ignore_errors=True)
    for rank, t in enumerate(done[: args.top], start=1):
        for seed in args.seeds:
            name = f"top{rank}_trial{t.number:02d}_seed{seed}"
            if (args.out / args.model / "lightning_logs" / name / "done").exists():
                continue
            run_fit(args, name, dict(t.params), seed=seed)


def report(args) -> None:
    """Trial table (CSV) and search-history figure for every study found in --out."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = args.out / "report"
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in SPACES if (args.out / f"optuna_{m}.db").exists()]
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.2), squeeze=False)
    for ax, model in zip(axes[0], models):
        args.model = model
        study = open_study(args)
        rows = []
        for t in study.get_trials():
            last = max(t.intermediate_values) if t.intermediate_values else None
            rows.append({
                "trial": t.number,
                "state": t.state.name.lower(),
                "lr": t.params.get("lr"),
                "weight_decay": t.params.get("weight_decay"),
                "batch_size": t.params.get("batch_size"),
                "iou": t.value if t.state == TrialState.COMPLETE else None,
                "best_iou_seen": max(t.intermediate_values.values()) if t.intermediate_values else None,
                "epochs": None if last is None else last + 1,
                "best_epoch": t.user_attrs.get("best_epoch"),
                "minutes": t.user_attrs.get("minutes"),
            })  # fmt: skip
        with (out / f"trials_{model}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        done = [r for r in rows if r["state"] == "complete"]
        pruned = [r for r in rows if r["state"] == "pruned"]
        ax.scatter([r["trial"] for r in done], [r["iou"] for r in done], color="#1f77b4", label="Prueba terminada")
        best, xs, ys = None, [], []
        for r in done:
            best = r["iou"] if best is None else max(best, r["iou"])
            xs.append(r["trial"])
            ys.append(best)
        ax.step(xs, ys, where="post", color="#d62728", label="Mejor hasta el momento")
        if done:
            low = max(min(r["iou"] for r in done) - 0.005, 0.85)
            ax.set_ylim(low, max(ys) + 0.003)
            # Pruned trials stop early and usually fall below the axis: draw those at its lower edge.
            ax.scatter([r["trial"] for r in pruned], [max(r["best_iou_seen"], low + 0.0004) for r in pruned], marker="x", color="#888888", label="Prueba podada (mejor IoU visto; en el borde si queda bajo el eje)")  # fmt: skip
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set_title(model)
        ax.set_xlabel("Prueba")
        ax.set_ylabel("IoU de agua en peru-dev")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(out / "historia_busqueda.png", dpi=200)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("search", "fixed", "confirm", "report"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, default=Path("outputs/m1"))
        if name == "report":
            continue
        p.add_argument("--model", choices=list(SPACES), required=True)
        p.add_argument("--trainer", default="cuda", help="configs/trainer/<name>.yaml")
        p.add_argument("extra", nargs="*", help="extra terratorch arguments, after --")
    p = sub.choices["search"]
    p.add_argument("--n-trials", type=int, required=True)
    p.add_argument("--deadline", type=float, help="Unix time after which no new trial starts")
    p.add_argument("--reset-running", action="store_true")
    p.add_argument("--sampler-seed", type=int, default=0, help="TPE seed; give each parallel worker its own")
    p.add_argument("--startup-trials", type=int, default=5, help="finished trials before pruning starts")
    p.add_argument("--warmup-epochs", type=int, default=10, help="epochs of a trial before it can be pruned")
    p = sub.choices["fixed"]
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight-decay", dest="weight_decay", type=float)
    p.add_argument("--batch-size", dest="batch_size", type=int)
    p = sub.choices["confirm"]
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--drop-other-checkpoints", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    {"search": search, "fixed": fixed, "confirm": confirm, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
