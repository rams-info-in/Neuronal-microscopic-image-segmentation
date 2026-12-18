"""
Put the full-image VALIDATION results of several runs into one comparison table.

Reads results/eval/*_val/summary.json (written by scripts/evaluate_full.py --split val) and prints one row
per run, sorted by pooled Dice. Saves results/eval/comparison_val.csv.

It deliberately reads only validation evaluations: models are compared and selected on validation.
The test set is evaluated once, for the selected model, with evaluate_full.py --split test --final.

Usage:  python scripts/compare_eval.py
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", default="results/eval")
    args = ap.parse_args()

    rows = []
    for path in sorted(Path(args.eval_dir).glob("*_val/summary.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        meta, g = s["meta"], s["groups"]
        o = g["overall"]
        row = {
            "run": Path(meta["run_dir"]).name, "arch": meta["arch"], "best_epoch": meta["best_epoch"],
            "n_images": o["n_images"],
            "micro_dice": o["micro_dice"], "mean_dice": o["mean_dice"], "std_dice": o["std_dice"],
            "precision": o["micro_precision"], "recall": o["micro_recall"], "iou": o["micro_iou"],
            "accuracy": o["micro_accuracy"], "specificity": o["micro_specificity"],
            "obj_f1": o["obj_f1"], "count_MAE": o["count_MAE"], "count_MPE%": o["count_MPE_signed_pct"],
        }
        for name in ("green", "red", "yellow"):
            if name in g:
                row[f"{name}_dice"] = g[name]["micro_dice"]
                row[f"{name}_n"] = g[name]["n_images"]
        row["s_per_image"] = o["inference_s_per_image"]
        row["peak_mb"] = meta.get("peak_gpu_mb_inference")
        row["params_M"] = meta["params_M"]
        rows.append(row)

    if not rows:
        print("No validation evaluations found. Run: python scripts/evaluate_full.py --run-dir <run> --split val")
        return 1
    table = pd.DataFrame(rows).sort_values("micro_dice", ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(table.round(4).to_string(index=False))
    out = Path(args.eval_dir) / "comparison_val.csv"
    table.to_csv(out, index=False)
    print(f"\nSaved {out}")
    print("Note: models within about 0.02 of each other are treated as tied (heuristic, not a significance test). "
          "Red scores rest on few validation images. Accuracy and specificity are close to 1 for every model "
          "because background pixels dominate; compare models mainly on Dice, IoU, precision and recall.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
