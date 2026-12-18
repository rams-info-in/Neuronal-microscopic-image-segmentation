"""
Run the experiment queue: ONE training process at a time, in order.

Order: for each fold, every model (the first fold is finished for all models before the next fold starts).

What happens after each training process ends (exit code of scripts/train.py):
  0  finished, or already finished (train.py skips it)
  3  CUDA out of memory   -> retry once with half the batch size (minimum 2), as a fresh run
  1  unexpected error     -> retry up to max_crash_retries times; train.py resumes from last.pt
  2  configuration / data error -> no retry; the queue continues with the next run

Usage:
  python scripts/run_queue.py --dry-run          # show what would run, run nothing
  python scripts/run_queue.py                    # run the queue
  python scripts/run_queue.py --only unet fpn    # only these models
  python scripts/run_queue.py --folds role_2     # other fold(s)
Press Ctrl+C to stop. Run the same command again to continue: finished runs are skipped and an
interrupted run resumes from its last finished epoch.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml


def effective_batch_size(base_cfg, overrides):
    batch = int(base_cfg["train"]["batch_size"])
    for item in overrides:
        key, _, value = item.partition("=")
        if key == "train.batch_size":
            batch = int(yaml.safe_load(value))
    return batch


def build_command(args, name, fold, overrides, batch_size=None):
    cmd = [sys.executable, args.train_script, "--config", args.config, "--name", name,
           "--set", f"data.split_col={fold}"]
    for item in overrides:
        cmd += ["--set", item]
    if batch_size is not None:
        cmd += ["--set", f"train.batch_size={batch_size}"]
    return cmd


def run_training(cmd, log_file):
    """Run one training process, echo its output live, keep a copy; return (exit code, run name)."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    run_name = None
    with open(log_file, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", env=env)
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                match = re.match(r"^(?:Run: |\[skip\] )(\S+)", line)
                if match:
                    run_name = match.group(1)
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
    return proc.returncode, run_name


def summarise(output_dir, run_name, fold, model):
    """One row for the final table, read from the run's summary.json and its best epoch in epochs.csv."""
    run_dir = Path(output_dir) / run_name
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return None
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    row = {"fold": fold, "model": model, "run": run_name, "best_epoch": s["best_epoch"],
           "epochs_run": s["epochs_run"], "val_micro_dice": s["best_val_micro_dice"],
           "train_min": round(s["train_time_s"] / 60, 1), "peak_alloc_mb": s["peak_alloc_mb"],
           "params_M": s["params_M"]}
    log = run_dir / "epochs.csv"
    if log.exists():
        df = pd.read_csv(log)
        best = df[df.epoch == s["best_epoch"]]
        if len(best):
            for col in ("val_precision", "val_recall", "val_iou", "val_green_dice", "val_red_dice", "val_yellow_dice"):
                if col in best.columns:
                    row[col] = round(float(best[col].iloc[0]), 4)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", default="configs/experiments.yaml")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--train-script", default="scripts/train.py", help="(for testing) alternative training script")
    ap.add_argument("--folds", nargs="+", default=None, help="override the folds listed in the experiments file")
    ap.add_argument("--only", nargs="+", default=None, help="run only these model names")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    queue = yaml.safe_load(Path(args.experiments).read_text(encoding="utf-8"))
    base_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    folds = args.folds or queue["folds"]
    models = [m for m in queue["models"] if not args.only or m["name"] in args.only]
    common = list(queue.get("common_overrides") or [])
    max_crash = int(queue.get("max_crash_retries", 2))
    halve = bool(queue.get("retry_oom_with_half_batch", True))
    output_dir = base_cfg.get("output_dir", "results/runs")

    print(f"Queue: folds {folds} x models {[m['name'] for m in models]}")
    print(f"Base config {args.config}: max_epochs={base_cfg['train']['max_epochs']}, "
          f"patience={base_cfg['train']['patience']}, batch_size={base_cfg['train']['batch_size']}, "
          f"crop={base_cfg['data']['crop']}, loss={base_cfg['loss']['name']}")
    if args.dry_run:
        for fold in folds:
            for m in models:
                print("  would run:", " ".join(build_command(args, f"{m['name']}_{fold}", fold, common + m["overrides"])))
        return 0

    log_dir = Path("results/queue_logs"); log_dir.mkdir(parents=True, exist_ok=True)
    queue_log = Path("results/queue_log.csv")
    if not queue_log.exists():
        with open(queue_log, "w", newline="") as f:
            csv.writer(f).writerow(["time", "fold", "model", "run_label", "attempt", "batch_size", "exit_code", "seconds"])
    rows, failures = [], []
    t_queue = time.time()

    try:
        for fold in folds:
            for m in models:
                overrides = common + m["overrides"]
                batch = effective_batch_size(base_cfg, overrides)
                label, forced_batch = f"{m['name']}_{fold}", None
                crash_retries, oom_retried, attempt = 0, False, 0
                run_name, status = None, "failed"
                while True:
                    attempt += 1
                    cmd = build_command(args, label, fold, overrides, forced_batch)
                    print(f"\n{'=' * 78}\n[{datetime.now():%H:%M:%S}] {label}  attempt {attempt}  "
                          f"batch {forced_batch or batch}\n{'=' * 78}")
                    t0 = time.time()
                    code, run_name = run_training(cmd, log_dir / f"{label}_attempt{attempt}.txt")
                    with open(queue_log, "a", newline="") as f:
                        csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), fold, m["name"],
                                                label, attempt, forced_batch or batch, code, round(time.time() - t0)])
                    if code == 0:
                        status = "ok"; break
                    if code == 3 and halve and not oom_retried and (forced_batch or batch) > 2:
                        oom_retried = True
                        forced_batch = max((forced_batch or batch) // 2, 2)
                        label = f"{m['name']}_{fold}_bs{forced_batch}"
                        print(f"-> out of memory: retrying as a fresh run with batch size {forced_batch}")
                        continue
                    if code == 1 and crash_retries < max_crash:
                        crash_retries += 1
                        print(f"-> unexpected error: retrying (resumes from the last finished epoch), "
                              f"retry {crash_retries}/{max_crash}")
                        continue
                    print(f"-> giving up on {label} (exit code {code}); continuing with the next run")
                    break
                if status == "ok" and run_name:
                    row = summarise(output_dir, run_name, fold, m["name"])
                    if row:
                        rows.append(row)
                if status != "ok":
                    failures.append(f"{label} (exit code {code})")
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again to continue (finished runs are skipped, "
              "an interrupted run resumes).")
        return 130

    print(f"\n{'=' * 78}\nQueue finished in {(time.time() - t_queue) / 60:.1f} min")
    if rows:
        table = pd.DataFrame(rows)
        Path("results").mkdir(exist_ok=True)
        table.to_csv("results/queue_summary.csv", index=False)
        pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
        print(table.drop(columns=["run"]).to_string(index=False))
        print("Saved results/queue_summary.csv (validation metrics at each run's best epoch)")
    if failures:
        print("FAILED:", "; ".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
