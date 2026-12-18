"""
Score saved prediction label images with the SAME metric code as scripts/evaluate_full.py.

For models that write their predictions to disk (for example Cellpose-SAM via scripts/run_cellpose.py).
A prediction file is read from <pred-dir>/<collection>/<image_name> (0 = background, any other value = foreground;
different values = different cells).

Two object-level views are reported:
  obj_*     connected components of the binarised prediction (identical to how the trained models are scored)
  native_*  the model's own cell ids (a cell split by the model counts as two cells)
Pixel metrics use the binarised prediction.

Rules: --split val for comparing models. --split test needs --final and is logged, exactly as in evaluate_full.py.

Usage:
  python scripts/score_predictions.py --pred-dir results/cellpose_cpsam --split-col role_1 --name cpsam_zeroshot_role_1
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_full as E


def filter_instances(labels, min_size):
    """Remove cells smaller than min_size pixels and renumber the rest 1..n."""
    n = int(labels.max()) if labels.size else 0
    if n == 0:
        return labels, 0
    keep = np.bincount(labels.ravel(), minlength=n + 1) >= min_size
    keep[0] = False
    mapping = np.zeros(n + 1, dtype=np.int64)
    mapping[keep] = np.arange(1, int(keep.sum()) + 1)
    return mapping[labels], int(keep.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--split-col", required=True, help="role_1 or role_2")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--name", required=True, help="result name, e.g. cpsam_zeroshot_role_1")
    ap.add_argument("--label", default=None, help="text shown as the architecture in comparison tables")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--min-size", type=int, default=200)
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.split == "test" and not args.final:
        print("ERROR: --split test is only for the FINAL model, chosen on validation. "
              "Finish model selection first, then add --final.", file=sys.stderr)
        return 2
    pred_dir = Path(args.pred_dir)
    manifest = pd.read_csv(args.manifest)
    rows = manifest[manifest[args.split_col] == args.split].copy()
    rows["_n"] = pd.to_numeric(rows["image_name"].astype(str).str.replace(".png", "", regex=False), errors="coerce")
    rows = rows.sort_values(["dataset", "_n"])
    missing = [f"{r.dataset}/{r.image_name}" for r in rows.itertuples()
               if not (pred_dir / str(r.dataset) / str(r.image_name)).exists()]
    if missing:
        print(f"ERROR: {len(missing)} of {len(rows)} prediction files are missing in {pred_dir} "
              f"(e.g. {missing[:3]}). Run the prediction script first.", file=sys.stderr)
        return 2

    times = {}
    if (pred_dir / "times.csv").exists():
        t = pd.read_csv(pred_dir / "times.csv")
        times = {(a, str(b)): s for a, b, s in zip(t.collection, t.image_name, t.seconds)}
    meta_in = json.loads((pred_dir / "meta.json").read_text()) if (pred_dir / "meta.json").exists() else {}

    out_dir = Path(args.out or f"results/eval/{args.name}_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.split == "test":
        log_path = Path("results/eval/test_evaluations.csv")
        previous = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=["run_dir"])
        others = sorted(set(previous["run_dir"].astype(str)) - {args.name})
        if others:
            print("\n" + "!" * 78 + "\nWARNING: the test set was already evaluated for other run(s): " + ", ".join(others)
                  + "\nTest scores must NOT be used to choose between models or checkpoints. "
                  "Treat any extra test evaluation as exploratory.\n" + "!" * 78 + "\n")

    print(f"Scoring {len(rows)} '{args.split}' images of {args.split_col} from {pred_dir}")
    records = []
    for r in rows.itertuples():
        truth_raw = np.asarray(Image.open(r.mask_path))
        truth = (truth_raw[..., 0] if truth_raw.ndim == 3 else truth_raw) > 0
        lab = np.asarray(Image.open(pred_dir / str(r.dataset) / str(r.image_name)))
        lab = lab[..., 0] if lab.ndim == 3 else lab
        if lab.shape != truth.shape:
            raise ValueError(f"Prediction and ground-truth sizes differ for {r.dataset}/{r.image_name}")
        pred = lab > 0
        tp, fp, fn, tn = E.pixel_counts(pred, truth)
        gt_labels, n_gt = E.label_objects(truth)
        comp_labels, n_comp = E.label_objects(pred, args.min_size)
        otp, ofp, ofn = E.match_objects(gt_labels, n_gt, comp_labels, n_comp, args.iou_thresh)
        nat_labels, n_nat = filter_instances(lab.astype(np.int64), args.min_size)
        ntp, nfp, nfn = E.match_objects(gt_labels, n_gt, nat_labels, n_nat, args.iou_thresh)
        records.append({"collection": r.dataset, "image_name": r.image_name, "height": truth.shape[0], "width": truth.shape[1],
                        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                        **{f"img_{k}": v for k, v in E.per_image_pixel_metrics(tp, fp, fn, tn).items()},
                        "n_true_objects": n_gt, "n_pred_objects": n_comp, "obj_tp": otp, "obj_fp": ofp, "obj_fn": ofn,
                        "native_n_pred_objects": n_nat, "native_obj_tp": ntp, "native_obj_fp": nfp, "native_obj_fn": nfn,
                        "inference_s": times.get((str(r.dataset), str(r.image_name)), np.nan)})

    per_image = pd.DataFrame(records)
    per_image.to_csv(out_dir / "per_image.csv", index=False)
    groups = {"overall": per_image}
    for name in sorted(per_image.collection.unique()):
        groups[name] = per_image[per_image.collection == name]
    summary = {}
    for name, df in groups.items():
        s = E.summarise_group(df, None)
        native = df.copy()
        native["obj_tp"], native["obj_fp"], native["obj_fn"] = df.native_obj_tp, df.native_obj_fp, df.native_obj_fn
        native["n_pred_objects"] = df.native_n_pred_objects
        ns = E.summarise_group(native, None)
        for key in ("obj_precision", "obj_recall", "obj_f1", "count_pred_total", "count_MAE", "count_MedAE",
                    "count_MPE_signed_pct", "count_MAPE_pct"):
            s[f"native_{key}"] = ns[key]
        summary[name] = s
    meta = {"run_dir": args.name, "split": args.split, "split_col": args.split_col, "arch": args.label or args.name,
            "best_epoch": None, "params_M": None, "peak_gpu_mb_inference": meta_in.get("peak_gpu_mb"),
            "prediction_settings": meta_in, "min_size": args.min_size, "iou_thresh": args.iou_thresh,
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            "note": "Scored from saved prediction files with the same metric code as evaluate_full.py. obj_* uses connected "
                    "components of the binarised prediction; native_* uses the model's own cell ids."}
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "groups": summary}, indent=2, default=float), encoding="utf-8")
    pd.DataFrame(summary).T.to_csv(out_dir / "summary.csv", index_label="group")

    if args.split == "test":                      # logged only after a successful run
        new_file = not log_path.exists()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["time", "run_dir", "best_epoch", "tile", "overlap", "threshold", "min_size"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), args.name, "", "", "", "", args.min_size])

    cols = ["n_images", "micro_dice", "micro_iou", "micro_precision", "micro_recall", "mean_dice", "std_dice",
            "obj_f1", "count_MAE", "count_MPE_signed_pct", "native_obj_f1", "native_count_MAE"]
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("\n" + pd.DataFrame(summary).T[cols].round(4).to_string())
    print(f"\nSaved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
