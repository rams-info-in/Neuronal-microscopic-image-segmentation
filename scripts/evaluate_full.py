"""
Full-image evaluation of ONE trained model on validation or test images.

What it does
  1. Loads best.pt from a finished run folder (the checkpoint chosen on validation during training).
  2. Predicts every COMPLETE image with tiled inference: overlapping tiles (default: the training crop size),
     blended with a smooth window and stitched back to the full image size.
  3. Compares the full-size prediction with the original ground-truth mask.
  4. Reports metrics overall and separately for each collection (green, red, yellow):
       - pixel level: accuracy, precision, recall/sensitivity, specificity, Dice/F1, IoU
         (pooled over all pixels = "micro", and per-image mean +- std = "macro")
       - object level (OUR implementation, not the authors' code): F1 at IoU >= 0.5 and counting error
       - computational: inference time per image, peak GPU memory, parameters
  5. Saves per-image results, a summary, and the predicted masks.

Rules built in
  * --split val : validation rows of the split the model was trained on (used to COMPARE models).
  * --split test: requires --final. Use it ONCE, for the model already selected on validation. Every test
    evaluation is logged in results/eval/test_evaluations.csv, and a warning is printed if the test set was
    already evaluated for a different model. Test scores must never be used to pick a model or checkpoint.

Usage
  python scripts/evaluate_full.py --run-dir results/runs/<run folder> --split val
  python scripts/evaluate_full.py --run-dir results/runs/<run folder> --split test --final
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # reuse ImageNet statistics and counts_to_metrics so metrics are defined identically

EIGHT_CONNECTED = np.ones((3, 3), dtype=int)   # same neighbourhood as skimage.measure.label's default in 2D


# ----------------------------------------------------------------------------- model and preprocessing
def load_model(run_dir, device):
    checkpoint = torch.load(Path(run_dir) / "best.pt", map_location=device, weights_only=False)
    cfg = checkpoint["cfg"]
    m = cfg["model"]
    model = getattr(smp, m["arch"])(encoder_name=m["encoder"], encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), cfg, checkpoint


def normalize_image(img, mode):
    """Identical to the preprocessing in train.py (CropDataset.__getitem__), applied to the whole image."""
    x = img.astype(np.float32)
    if mode == "percentile":
        sampled = img[::8, ::8, :].astype(np.float32)
        lo, hi = np.percentile(sampled, [1.0, 99.8], axis=(0, 1))
        x = np.clip((x - lo.astype(np.float32)) / np.maximum(hi.astype(np.float32) - lo.astype(np.float32), 1.0), 0.0, 1.0)
    else:
        x = (x / 255.0 - T.IMAGENET_MEAN) / T.IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


# ----------------------------------------------------------------------------- tiled inference
def tile_window(tile):
    """Smooth weights: 1.0 in the tile centre, 0.1 at its border, so overlapping tiles blend without seams."""
    ramp = 1.0 - 0.9 * np.abs(np.linspace(-1.0, 1.0, tile, dtype=np.float32))
    return np.outer(ramp, ramp).astype(np.float32)


def _padding(size, tile, stride):
    return tile - size if size <= tile else (stride - (size - tile) % stride) % stride


@torch.no_grad()
def predict_probability(model, x_chw, tile, overlap, batch, device, amp):
    """Foreground probability for a complete image, shape (H, W), by overlapping tiles."""
    _, H, W = x_chw.shape
    stride = tile - overlap
    pad_h, pad_w = _padding(H, tile, stride), _padding(W, tile, stride)
    xp = np.pad(x_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect") if (pad_h or pad_w) else x_chw
    Hp, Wp = xp.shape[1:]
    window = tile_window(tile)
    acc = np.zeros((Hp, Wp), dtype=np.float32)
    weight_sum = np.zeros((Hp, Wp), dtype=np.float32)
    coords = [(y, x) for y in range(0, Hp - tile + 1, stride) for x in range(0, Wp - tile + 1, stride)]
    for start in range(0, len(coords), batch):
        chunk = coords[start:start + batch]
        tiles = torch.from_numpy(np.stack([xp[:, y:y + tile, x:x + tile] for y, x in chunk])).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(tiles)
        probs = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
        for (y, x), p in zip(chunk, probs):
            acc[y:y + tile, x:x + tile] += p * window
            weight_sum[y:y + tile, x:x + tile] += window
    return (acc / weight_sum)[:H, :W]


# ----------------------------------------------------------------------------- metrics helpers
def pixel_counts(pred, truth):
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum()); tn = int((~pred & ~truth).sum())
    return tp, fp, fn, tn


def per_image_pixel_metrics(tp, fp, fn, tn):
    """Per-image values. Both masks empty = correct empty prediction -> Dice/IoU 1.0.
    Precision is undefined (NaN) when nothing is predicted, recall when there is no true foreground."""
    both_empty = (tp + fp + fn) == 0
    dice = 1.0 if both_empty else 2 * tp / (2 * tp + fp + fn)
    total = tp + fp + fn + tn
    return {
        "accuracy": (tp + tn) / total if total > 0 else np.nan,
        "precision": tp / (tp + fp) if (tp + fp) > 0 else np.nan,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else np.nan,
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else np.nan,
        "dice": dice,
        "f1": dice,  # Binary F1 and Dice are mathematically identical.
        "iou": 1.0 if both_empty else tp / (tp + fp + fn),
    }


def label_objects(mask, min_size=0):
    labels, n = ndi.label(mask, structure=EIGHT_CONNECTED)
    if n and min_size > 0:
        keep = np.bincount(labels.ravel(), minlength=n + 1) >= min_size
        keep[0] = False
        mapping = np.zeros(n + 1, dtype=np.int64)
        mapping[keep] = np.arange(1, int(keep.sum()) + 1)
        labels, n = mapping[labels], int(keep.sum())
    return labels, n


def match_objects(gt_labels, n_gt, pred_labels, n_pred, iou_thresh):
    """Greedy one-to-one matching at IoU >= threshold, processing eligible pairs from highest IoU down. This simple implementation is not globally optimal bipartite assignment."""
    if n_gt == 0 or n_pred == 0:
        return 0, n_pred, n_gt
    both = (gt_labels > 0) & (pred_labels > 0)
    pair = gt_labels[both].astype(np.int64) * (n_pred + 1) + pred_labels[both]
    inter = np.bincount(pair, minlength=(n_gt + 1) * (n_pred + 1)).reshape(n_gt + 1, n_pred + 1)[1:, 1:]
    area_g = np.bincount(gt_labels.ravel(), minlength=n_gt + 1)[1:]
    area_p = np.bincount(pred_labels.ravel(), minlength=n_pred + 1)[1:]
    iou = inter / np.maximum(area_g[:, None] + area_p[None, :] - inter, 1)
    gi, pj = np.where(iou >= iou_thresh)
    used_g, used_p, tp = set(), set(), 0
    for k in np.argsort(-iou[gi, pj]):
        g, p = int(gi[k]), int(pj[k])
        if g not in used_g and p not in used_p:
            used_g.add(g); used_p.add(p); tp += 1
    return tp, n_pred - tp, n_gt - tp


def summarise_group(df, timing):
    """All metrics for one group of per-image rows."""
    tp, fp, fn, tn = (int(df[c].sum()) for c in ("tp", "fp", "fn", "tn"))
    out = {"n_images": len(df), "n_images_empty_truth": int((df.n_true_objects == 0).sum())}
    for name, value in T.counts_to_metrics(tp, fp, fn, tn).items():
        out[f"micro_{name}"] = value
    for name in ("accuracy", "precision", "recall", "specificity", "dice", "f1", "iou"):
        values = df[f"img_{name}"].dropna()
        out[f"mean_{name}"] = float(values.mean()) if len(values) else np.nan
        out[f"std_{name}"] = float(values.std()) if len(values) > 1 else np.nan
        out[f"n_{name}"] = int(len(values))
    otp, ofp, ofn = (int(df[c].sum()) for c in ("obj_tp", "obj_fp", "obj_fn"))
    out.update({
        "obj_tp": otp, "obj_fp": ofp, "obj_fn": ofn,
        "obj_precision": otp / max(otp + ofp, 1), "obj_recall": otp / max(otp + ofn, 1),
        "obj_f1": 2 * otp / max(2 * otp + ofp + ofn, 1),
    })
    diff = (df.n_pred_objects - df.n_true_objects).to_numpy(dtype=float)
    true = df.n_true_objects.to_numpy(dtype=float)
    out.update({
        "count_true_total": int(true.sum()), "count_pred_total": int(df.n_pred_objects.sum()),
        "count_MAE": float(np.abs(diff).mean()), "count_MedAE": float(np.median(np.abs(diff))),
        "count_MPE_signed_pct": float((diff / np.maximum(true, 1)).mean() * 100),
        "count_MAPE_pct": float((np.abs(diff) / np.maximum(true, 1)).mean() * 100),
    })
    out["inference_s_per_image"] = float(df.inference_s.mean())
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="finished run folder containing best.pt")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test (final, already selected model)")
    ap.add_argument("--manifest", default=None, help="default: the manifest recorded in the checkpoint")
    ap.add_argument("--tile", type=int, default=None, help="tile size; default = training crop size")
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8, help="tiles per forward pass")
    ap.add_argument("--threshold", type=float, default=0.5, help="probability threshold for foreground")
    ap.add_argument("--min-size", type=int, default=200, help="object level only: drop predicted objects smaller than this (pixels)")
    ap.add_argument("--iou-thresh", type=float, default=0.5, help="object level: IoU needed to count a match")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-save-masks", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="TESTING: only the first N images per collection")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.split == "test" and not args.final:
        print("ERROR: --split test is only for the FINAL model, chosen on validation. "
              "Finish model selection first, then add --final.", file=sys.stderr)
        return 2
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    amp = device.type == "cuda" and not args.no_amp

    run_dir = Path(args.run_dir)
    if not (run_dir / "best.pt").exists():
        print(f"ERROR: {run_dir / 'best.pt'} not found (is the run finished?)", file=sys.stderr)
        return 2
    model, cfg, checkpoint = load_model(run_dir, device)
    tile = args.tile or int(cfg["data"]["crop"])
    if tile % 32 or not (0 <= args.overlap < tile):
        print("ERROR: tile must be divisible by 32 and overlap must be smaller than the tile.", file=sys.stderr)
        return 2
    split_col = cfg["data"]["split_col"]
    manifest = pd.read_csv(args.manifest or cfg["data"]["manifest"])
    rows = manifest[manifest[split_col] == args.split].copy()
    if args.split == "val":
        print(f"Validation images of {split_col} (the split this model was trained with): {len(rows)}")
    rows["_n"] = pd.to_numeric(rows["image_name"].astype(str).str.replace(".png", "", regex=False), errors="coerce")
    rows = rows.sort_values(["dataset", "_n"])
    if args.limit:
        rows = rows.groupby("dataset").head(args.limit)
    if rows.empty:
        print(f"ERROR: no '{args.split}' rows in column {split_col}.", file=sys.stderr)
        return 2

    out_dir = Path(args.out or f"results/eval/{run_dir.name}_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = None
    if args.split == "test":
        # Check prior use now, but only record this evaluation after it completes successfully.
        log_path = Path("results/eval/test_evaluations.csv")
        previous = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=["run_dir"])
        others = sorted(set(previous["run_dir"].astype(str)) - {str(run_dir)})
        if others:
            print("\n" + "!" * 78 + "\nWARNING: the test set was already evaluated for other run(s): "
                  + ", ".join(others) + "\nTest scores must NOT be used to choose between models or checkpoints. "
                  "Treat any extra test evaluation as exploratory.\n" + "!" * 78 + "\n")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Run {run_dir.name} | arch {cfg['model']['arch']} + {cfg['model']['encoder']} | best epoch "
          f"{checkpoint['epoch']} | {n_params / 1e6:.1f} M parameters")
    print(f"Evaluating {len(rows)} complete '{args.split}' images | device {device} | AMP {amp} | "
          f"tile {tile}, overlap {args.overlap}, batch {args.batch}, threshold {args.threshold}")

    if device.type == "cuda":           # warm-up so the first image's timing is not inflated
        with torch.no_grad():
            model(torch.zeros(args.batch, 3, tile, tile, device=device))
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

    records = []
    for i, r in enumerate(rows.itertuples(), start=1):
        img = np.asarray(Image.open(r.image_path).convert("RGB"))
        truth_raw = np.asarray(Image.open(r.mask_path))
        truth = (truth_raw[..., 0] if truth_raw.ndim == 3 else truth_raw) > 0
        if img.shape[:2] != truth.shape:
            raise ValueError(f"Image/mask size mismatch: {r.image_path}")
        x = normalize_image(img, cfg["data"]["normalize"])
        t0 = time.time()
        prob = predict_probability(model, x, tile, args.overlap, args.batch, device, amp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.time() - t0
        pred = prob > args.threshold

        tp, fp, fn, tn = pixel_counts(pred, truth)
        gt_labels, n_gt = label_objects(truth)
        pred_labels, n_pred = label_objects(pred, args.min_size)
        otp, ofp, ofn = match_objects(gt_labels, n_gt, pred_labels, n_pred, args.iou_thresh)
        row = {"collection": r.dataset, "image_name": r.image_name, "height": truth.shape[0], "width": truth.shape[1],
               "tp": tp, "fp": fp, "fn": fn, "tn": tn,
               **{f"img_{k}": v for k, v in per_image_pixel_metrics(tp, fp, fn, tn).items()},
               "n_true_objects": n_gt, "n_pred_objects": n_pred, "obj_tp": otp, "obj_fp": ofp, "obj_fn": ofn,
               "inference_s": seconds}
        records.append(row)
        if not args.no_save_masks:
            mask_dir = out_dir / "pred_masks" / str(r.dataset)
            mask_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray((pred * 255).astype(np.uint8)).save(mask_dir / str(r.image_name))
        if i % 20 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)} images done", flush=True)

    per_image = pd.DataFrame(records)
    per_image.to_csv(out_dir / "per_image.csv", index=False)
    groups = {"overall": per_image}
    for name in sorted(per_image.collection.unique()):
        groups[name] = per_image[per_image.collection == name]
    summary = {name: summarise_group(df, None) for name, df in groups.items()}
    peak_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else None
    meta = {"run_dir": str(run_dir), "split": args.split, "arch": cfg["model"]["arch"], "encoder": cfg["model"]["encoder"],
            "best_epoch": checkpoint["epoch"], "val_micro_dice_during_training": checkpoint.get("val_micro_dice"),
            "params_M": round(n_params / 1e6, 2), "peak_gpu_mb_inference": peak_mb, "tile": tile,
            "overlap": args.overlap, "batch": args.batch, "threshold": args.threshold, "min_size": args.min_size,
            "iou_thresh": args.iou_thresh, "normalize": cfg["data"]["normalize"], "device": str(device), "amp": amp,
            "torch": torch.__version__, "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            "note": "Pixel metrics use the thresholded full-image prediction. Object metrics use connected components "
                    "(8-neighbour) with small predicted objects removed; this is our implementation, not the authors' "
                    "post-processing (no hole filling, smoothing or watershed)."}
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "groups": summary}, indent=2, default=float), encoding="utf-8")
    pd.DataFrame(summary).T.to_csv(out_dir / "summary.csv", index_label="group")

    # Record only completed test evaluations; interrupted runs are not logged as completed.
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not log_path.exists()
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["time", "run_dir", "best_epoch", "tile", "overlap", "threshold", "min_size"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), str(run_dir), checkpoint["epoch"],
                        tile, args.overlap, args.threshold, args.min_size])

    cols = ["n_images", "micro_dice", "micro_iou", "micro_accuracy", "micro_precision", "micro_recall",
            "micro_specificity", "mean_accuracy", "std_accuracy", "mean_dice", "std_dice",
            "mean_specificity", "std_specificity", "obj_f1", "count_MAE", "count_MPE_signed_pct"]
    table = pd.DataFrame(summary).T[cols]
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    print("\n" + table.round(4).to_string())
    print(f"\ninference: {per_image.inference_s.mean():.2f} s/image"
          + (f" | peak GPU memory {peak_mb:.0f} MB" if peak_mb is not None else ""))
    print(f"Saved to {out_dir} (summary.json, summary.csv, per_image.csv" + ("" if args.no_save_masks else ", pred_masks/") + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
