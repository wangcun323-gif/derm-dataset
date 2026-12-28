import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(REPO_ROOT, "公开数据集", "HAM10000")
IMG_DIR = os.path.join(BASE_DIR, "images")
REPORT_DIR = os.path.join(BASE_DIR, "cleaning_report")
OUT_DIR = os.path.join(BASE_DIR, "cleaned")

AUDIT_CSV = os.path.join(REPORT_DIR, "audit_metrics.csv")
DUPS_CSV = os.path.join(REPORT_DIR, "true_near_duplicates.csv")

# Fixed canonical 7-class alphabetical mapping (standard HAM10000 convention)
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

MAE_DROP_THRESH = 1.5
RANDOM_SEED = 42


def find_connected_components(edges):
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in edges:
        if a not in parent:
            parent[a] = a
        if b not in parent:
            parent[b] = b
        union(a, b)

    groups = {}
    for node in parent:
        r = find(node)
        groups.setdefault(r, []).append(node)
    return list(groups.values())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(AUDIT_CSV)
    dups = pd.read_csv(DUPS_CSV)

    print(f"Loaded {len(df)} audited samples ({df['lesion_id'].nunique()} unique lesions).")

    # 1. Identify exact & near-identical duplicates within the same lesion (MD5 match or RGB MAE <= 1.5)
    dup_mask = dups["same_lesion"] & (dups["same_md5"] | (dups["rgb_mae"] <= MAE_DROP_THRESH))
    target_pairs = dups[dup_mask].copy()
    print(f"\nFound {len(target_pairs)} duplicate/near-identical pairs to deduplicate (same_md5 or MAE <= {MAE_DROP_THRESH}):")
    if len(target_pairs) > 0:
        print(target_pairs[["image_id_1", "image_id_2", "lesion_id_1", "dx_1", "same_md5", "rgb_mae", "rgb_rmse"]].to_string(index=False))

    edges = list(zip(target_pairs["image_id_1"], target_pairs["image_id_2"]))
    components = find_connected_components(edges)

    df_idx = df.set_index("image_id")
    dropped_rows = []
    drop_ids = set()

    for comp in components:
        # Keep the sharpest image (highest lap_var), tie-break by smallest image_id
        comp_sorted = sorted(comp, key=lambda iid: (-float(df_idx.loc[iid, "lap_var"]), iid))
        kept = comp_sorted[0]
        for rem in comp_sorted[1:]:
            drop_ids.add(rem)
            # Find matching pair row for logging
            m = target_pairs[
                ((target_pairs["image_id_1"] == kept) & (target_pairs["image_id_2"] == rem))
                | ((target_pairs["image_id_1"] == rem) & (target_pairs["image_id_2"] == kept))
            ]
            same_md5 = bool(m["same_md5"].iloc[0]) if len(m) > 0 else False
            mae_val = float(m["rgb_mae"].iloc[0]) if len(m) > 0 else np.nan
            reason = "exact_md5_duplicate" if same_md5 else f"near_identical_duplicate(mae={mae_val:.3f})"
            row_info = df_idx.loc[rem]
            dropped_rows.append({
                "image_id": rem,
                "kept_image_id": kept,
                "lesion_id": row_info["lesion_id"],
                "dx": row_info["dx"],
                "dx_type": row_info["dx_type"],
                "lap_var_dropped": float(row_info["lap_var"]),
                "lap_var_kept": float(df_idx.loc[kept, "lap_var"]),
                "same_md5": same_md5,
                "rgb_mae": mae_val,
                "reason": reason,
            })

    dropped_df = pd.DataFrame(dropped_rows)
    clean_df = df[~df["image_id"].isin(drop_ids)].copy().reset_index(drop=True)
    print(f"\nDeduplication complete: dropped {len(drop_ids)} images -> {len(clean_df)} clean images ({clean_df['lesion_id'].nunique()} unique lesions).")

    # 2. Standardize columns (non-destructive; no global imputation to avoid leakage)
    clean_df["label_idx"] = clean_df["dx"].map(LABEL_TO_IDX)
    assert clean_df["label_idx"].isna().sum() == 0, "Unmapped dx label found!"
    clean_df["sex"] = clean_df["sex"].fillna("unknown").astype(str).str.strip().str.lower()
    clean_df["localization"] = clean_df["localization"].fillna("unknown").astype(str).str.strip().str.lower()
    clean_df["age_missing"] = clean_df["age"].isna().astype(int)
    clean_df["image_rel_path"] = clean_df["image_id"].apply(lambda x: os.path.join("images", f"{x}.jpg"))
    clean_df["image_abs_path"] = clean_df["image_id"].apply(lambda x: os.path.join(IMG_DIR, f"{x}.jpg"))

    # Verify all image files exist
    missing_files = [p for p in clean_df["image_abs_path"] if not os.path.exists(p)]
    assert len(missing_files) == 0, f"Missing image files: {missing_files[:5]}"

    # 3. Leak-free 5-fold stratified split at lesion level (stratified by dx + image-count bucket
    #    so both lesion counts AND image counts are tightly balanced across folds, especially rare classes)
    lesion_tbl = (
        clean_df.groupby("lesion_id")
        .agg(dx=("dx", "first"), n_imgs=("image_id", "count"))
        .reset_index()
    )
    lesion_tbl["strat_key"] = lesion_tbl["dx"] + "_" + lesion_tbl["n_imgs"].clip(upper=2).astype(str)
    # Fallback to dx alone if any (dx, bucket) stratum has < 5 lesions
    key_counts = lesion_tbl["strat_key"].value_counts()
    rare_keys = set(key_counts[key_counts < 5].index)
    lesion_tbl.loc[lesion_tbl["strat_key"].isin(rare_keys), "strat_key"] = lesion_tbl.loc[
        lesion_tbl["strat_key"].isin(rare_keys), "dx"
    ]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    lesion_tbl["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(lesion_tbl, lesion_tbl["strat_key"])):
        lesion_tbl.loc[val_idx, "fold"] = fold_idx

    clean_df = clean_df.merge(lesion_tbl[["lesion_id", "fold"]], on="lesion_id", how="left")
    assert (clean_df["fold"] >= 0).all(), "Some rows were not assigned a fold!"

    # Verify zero lesion_id overlap across all 5 folds
    fold_lesions = [set(clean_df.loc[clean_df["fold"] == f, "lesion_id"]) for f in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            overlap = fold_lesions[i] & fold_lesions[j]
            assert len(overlap) == 0, f"Lesion leakage between fold {i} and fold {j}: {len(overlap)}"

    # Map folds -> standard 60% train / 20% val / 20% test (matching PanDerm protocol)
    fold_to_split = {0: "train", 1: "train", 2: "train", 3: "val", 4: "test"}
    clean_df["split"] = clean_df["fold"].map(fold_to_split)

    # Assert zero lesion overlap between train/val/test
    train_l = set(clean_df.loc[clean_df["split"] == "train", "lesion_id"])
    val_l = set(clean_df.loc[clean_df["split"] == "val", "lesion_id"])
    test_l = set(clean_df.loc[clean_df["split"] == "test", "lesion_id"])
    assert len(train_l & val_l) == 0 and len(train_l & test_l) == 0 and len(val_l & test_l) == 0
    print("Zero-leakage assertion PASSED across all 5 folds and train/val/test splits!")

    # Order columns cleanly
    keep_cols = [
        "image_id", "lesion_id", "dx", "label_idx", "dx_type",
        "age", "age_missing", "sex", "localization",
        "lap_var", "grad_energy", "mean_lum", "std_lum",
        "fold", "split", "image_rel_path", "image_abs_path",
    ]
    clean_df = clean_df[keep_cols]

    # Save outputs
    all_csv = os.path.join(OUT_DIR, "ham10000_clean_all.csv")
    train_csv = os.path.join(OUT_DIR, "train.csv")
    val_csv = os.path.join(OUT_DIR, "val.csv")
    test_csv = os.path.join(OUT_DIR, "test.csv")
    dropped_csv = os.path.join(OUT_DIR, "dropped_samples.csv")
    summary_json = os.path.join(OUT_DIR, "cleaning_summary.json")

    clean_df.to_csv(all_csv, index=False, encoding="utf-8-sig")
    clean_df[clean_df["split"] == "train"].to_csv(train_csv, index=False, encoding="utf-8-sig")
    clean_df[clean_df["split"] == "val"].to_csv(val_csv, index=False, encoding="utf-8-sig")
    clean_df[clean_df["split"] == "test"].to_csv(test_csv, index=False, encoding="utf-8-sig")
    dropped_df.to_csv(dropped_csv, index=False, encoding="utf-8-sig")

    # Print and save distribution summary
    split_dist = pd.crosstab(clean_df["dx"], clean_df["split"])[["train", "val", "test"]]
    split_dist["total"] = split_dist.sum(axis=1)
    split_pct = (split_dist.div(split_dist.sum(axis=0), axis=1) * 100).round(2)

    print("\n=== Split Image Counts by Class ===")
    print(split_dist.to_string())
    print(f"\nSplit totals (images):  train={int((clean_df['split']=='train').sum())}, "
          f"val={int((clean_df['split']=='val').sum())}, test={int((clean_df['split']=='test').sum())}")
    print(f"Split totals (lesions): train={len(train_l)}, val={len(val_l)}, test={len(test_l)}")

    print("\n=== Split Class Proportions (%) ===")
    print(split_pct.to_string())

    # Compute inverse-frequency class weights from train split only
    train_counts = clean_df[clean_df["split"] == "train"]["dx"].value_counts()
    n_train = len(clean_df[clean_df["split"] == "train"])
    class_weights = {c: round(n_train / (len(CLASS_NAMES) * int(train_counts[c])), 4) for c in CLASS_NAMES}

    summary = {
        "raw_images": int(len(df)),
        "dropped_images": int(len(drop_ids)),
        "clean_images": int(len(clean_df)),
        "unique_lesions": int(clean_df["lesion_id"].nunique()),
        "dedup_rule": f"same_lesion AND (same_md5 OR rgb_mae <= {MAE_DROP_THRESH})",
        "split_protocol": "Lesion-level StratifiedKFold(n_splits=5, stratify=(dx, min(n_imgs,2)), seed=42); train=folds 0-2, val=fold 3, test=fold 4",
        "zero_lesion_leakage_verified": True,
        "label_to_idx": LABEL_TO_IDX,
        "split_image_counts": {s: int((clean_df["split"] == s).sum()) for s in ["train", "val", "test"]},
        "split_lesion_counts": {"train": len(train_l), "val": len(val_l), "test": len(test_l)},
        "class_counts_by_split": split_dist.to_dict(),
        "suggested_train_class_weights_balanced": class_weights,
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSaved all cleaned files to: {OUT_DIR}")


if __name__ == "__main__":
    main()
