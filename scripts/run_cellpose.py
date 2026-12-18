"""
Run Cellpose-SAM ZERO-SHOT (no training on our data) on the VALIDATION images of one or more splits.

Writes one 16-bit label image per input image (0 = background, 1..N = one id per detected cell) and a timing
table. It only saves predictions; scripts/score_predictions.py scores them with the same metric code as
scripts/evaluate_full.py.

Safety: only rows labelled "val" in the chosen split columns are used, so the test set is never read.
Images that appear in the validation set of both splits are predicted once (zero-shot predictions do not
depend on the split). A repeated command skips images that already have a prediction (resumes).

Usage:
  python scripts/run_cellpose.py --limit 2 --out results/cellpose_smoke     # quick check: 2 images per collection
  python scripts/run_cellpose.py                                            # all validation images of role_1 and role_2
"""
import argparse
import csv
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from cellpose import models


def load_rows(manifest_path, split_cols):
    m = pd.read_csv(manifest_path)
    selected = np.zeros(len(m), dtype=bool)
    for col in split_cols:
        selected |= (m[col] == "val").to_numpy()
    rows = m[selected].drop_duplicates(subset=["dataset", "image_name"]).copy()
    for col in split_cols:
        assert not (rows[col] == "test").any(), "a test image was selected; refusing to continue"
    rows["_n"] = pd.to_numeric(rows["image_name"].astype(str).str.replace(".png", "", regex=False), errors="coerce")
    return rows.sort_values(["dataset", "_n"])


def segment(model, img, args, state):
    """Run Cellpose-SAM on one image. On CUDA out-of-memory the batch size is halved and the smaller
    size is kept for all following images (state["batch"]), so the failure is not repeated every image."""
    while True:
        try:
            masks, _, _ = model.eval(img, batch_size=state["batch"], flow_threshold=args.flow_threshold,
                                     cellprob_threshold=args.cellprob_threshold, diameter=args.diameter,
                                     normalize=True)
            return masks, state["batch"]
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            if state["batch"] == 1:
                raise
            state["batch"] //= 2
            print(f"  out of memory -> using batch_size {state['batch']} from now on", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--split-cols", nargs="+", default=["role_1", "role_2"])
    ap.add_argument("--model", default="cpsam", help="built-in model name (cpsam = original Cellpose-SAM)")
    ap.add_argument("--out", default="results/cellpose_cpsam")
    ap.add_argument("--batch-size", type=int, default=8, help="number of 256 x 256 patches per forward pass")
    ap.add_argument("--flow-threshold", type=float, default=0.4)
    ap.add_argument("--cellprob-threshold", type=float, default=0.0)
    ap.add_argument("--diameter", type=float, default=None, help="optional; Cellpose-SAM does not need it")
    ap.add_argument("--input", choices=["rgb", "max"], default="rgb",
                    help="rgb = image as is; max = per-pixel maximum over the colour channels, repeated 3 times")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images per collection (quick check)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu"])
    args = ap.parse_args()

    rows = load_rows(args.manifest, args.split_cols)
    if args.limit:
        rows = rows.groupby("dataset").head(args.limit)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    use_gpu = torch.cuda.is_available() and args.device != "cpu"
    print(f"Cellpose-SAM zero-shot | model '{args.model}' | {len(rows)} validation images "
          f"({', '.join(f'{k}: {v}' for k, v in rows.dataset.value_counts().sort_index().items())}) | "
          f"device {'cuda: ' + torch.cuda.get_device_name(0) if use_gpu else 'cpu'}")

    model = models.CellposeModel(gpu=use_gpu, pretrained_model=args.model)
    loaded = Path(str(model.pretrained_model)).name
    if args.model in getattr(models, "MODEL_NAMES", []) and loaded != args.model:
        raise ValueError(f"Requested model '{args.model}' but '{loaded}' was loaded (Cellpose falls back to its "
                         "default model when a name is not found).")
    print(f"Loaded: {model.pretrained_model} | backbone: {getattr(model, 'backbone', 'unknown')} | "
          f"input mode: {args.input}", flush=True)

    model.eval(np.zeros((256, 256, 3), dtype=np.uint8), batch_size=1)      # warm-up, so timings are not inflated
    if use_gpu:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

    times_path = out / "times.csv"
    new_file = not times_path.exists()
    done = skipped = 0
    state = {"batch": args.batch_size}
    t_start = time.time()
    with open(times_path, "a", newline="") as tf:
        writer = csv.writer(tf)
        if new_file:
            writer.writerow(["collection", "image_name", "seconds", "n_cells", "batch_size_used"])
        for r in rows.itertuples():
            target = out / str(r.dataset) / str(r.image_name)
            if target.exists():
                skipped += 1
                continue
            img = np.asarray(Image.open(r.image_path).convert("RGB"))
            if args.input == "max":
                img = np.repeat(img.max(axis=2, keepdims=True), 3, axis=2)
            t0 = time.time()
            masks, batch_used = segment(model, img, args, state)
            if use_gpu:
                torch.cuda.synchronize()
            seconds = time.time() - t0
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.asarray(masks).astype(np.uint16)).save(target)
            n_cells = int(np.asarray(masks).max()) if np.asarray(masks).size else 0
            writer.writerow([r.dataset, r.image_name, round(seconds, 3), n_cells, batch_used]); tf.flush()
            done += 1
            if done % 10 == 0 or done == 1:
                elapsed = time.time() - t_start
                remaining = (len(rows) - skipped - done) * elapsed / done
                print(f"  {done + skipped}/{len(rows)} images | last {seconds:.1f}s, {n_cells} cells | "
                      f"about {remaining / 60:.0f} min left", flush=True)

    meta = {"model": args.model, "loaded_file": str(model.pretrained_model), "backbone": getattr(model, "backbone", None),
            "input": args.input, "batch_size": args.batch_size, "flow_threshold": args.flow_threshold,
            "cellprob_threshold": args.cellprob_threshold, "diameter": args.diameter, "normalize": True,
            "split_cols": args.split_cols, "n_images": len(rows), "newly_predicted": done, "skipped_existing": skipped,
            "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 1e6) if use_gpu else None,
            "cellpose": getattr(__import__("cellpose"), "version", None), "torch": torch.__version__,
            "finished_at": datetime.now().isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    t = pd.read_csv(times_path)
    print(f"\nDone. {done} new, {skipped} already existed. Median {t.seconds.median():.1f} s/image"
          + (f" | peak GPU memory {meta['peak_gpu_mb']:.0f} MB" if use_gpu else "") + f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
