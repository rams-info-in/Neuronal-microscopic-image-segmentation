"""
Build data/manifest.csv: one row per usable labelled image (image path, mask path, collection, animal, partition)
plus two animal-grouped train/validation splits (columns role_1 and role_2). The official test images stay "test".

Run from the project root, with the dataset unpacked to data/dataset_v2/{green,yellow,red} and the
dataset's metadata_v2.xlsx saved as data/metadata_v2.xlsx.

  python scripts/make_manifest.py
"""
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

SEEDS, VAL_FRAC = [42, 43], 0.2
root = Path("data/dataset_v2")

meta = pd.read_excel("data/metadata_v2.xlsx")
meta = meta[meta.partition.isin(["trainval", "test"])].copy()
meta["animal_id"] = meta.animal_id.astype(str).str.strip()
meta["image_path"] = [str(root / d / p / "images" / n)
                      for d, p, n in zip(meta.dataset, meta.partition, meta.image_name)]
meta["mask_path"] = [str(root / d / p / "ground_truths" / "masks" / n)
                     for d, p, n in zip(meta.dataset, meta.partition, meta.image_name)]

ok = [Path(i).exists() and Path(m).exists() for i, m in zip(meta.image_path, meta.mask_path)]
print("Dropped (image or mask file missing):")
print(meta.loc[[not x for x in ok], ["dataset", "partition", "image_name"]].to_string(index=False))
meta = meta[ok].reset_index(drop=True)

# official test stays test; trainval is split into train/val by animal, twice
tv = meta[meta.partition == "trainval"]
for k, seed in enumerate(SEEDS, start=1):
    col = f"role_{k}"
    meta[col] = "test"
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=seed)
    tr, va = next(gss.split(tv, groups=tv.animal_id))
    meta.loc[tv.index[tr], col] = "train"
    meta.loc[tv.index[va], col] = "val"

    print(f"\n=== Split {k} (seed {seed}) ===")
    print(pd.crosstab(meta.dataset, meta[col], margins=True))
    animals = lambda r: set(meta[meta[col] == r].animal_id)
    print("Animals shared between train and val:", len(animals("train") & animals("val")), "(must be 0)")

v1 = set(meta.loc[meta.role_1 == "val", "image_name"].astype(str) + meta.loc[meta.role_1 == "val", "dataset"])
v2 = set(meta.loc[meta.role_2 == "val", "image_name"].astype(str) + meta.loc[meta.role_2 == "val", "dataset"])
print("\nImages in both validation sets:", len(v1 & v2))

test = meta[meta.partition == "test"]
print("Test images whose animal is also in trainval:",
      int(test.animal_id.isin(set(tv.animal_id)).sum()), "of", len(test))

meta.to_csv("data/manifest.csv", index=False)
print("\nSaved data/manifest.csv with", len(meta), "rows")
