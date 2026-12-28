import os
import hashlib
import base64
from io import BytesIO
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(REPO_ROOT, "公开数据集", "HAM10000")
IMG_DIR = os.path.join(BASE_DIR, "images")
META_CSV = os.path.join(BASE_DIR, "HAM10000_metadata.csv")
OUT_DIR = os.path.join(BASE_DIR, "cleaning_report")


def compute_dhash(gray_arr, hash_size=8):
    # Resize to (hash_size + 1, hash_size) via PIL for fast perceptual dHash (64-bit)
    im = Image.fromarray(gray_arr).resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(im, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def analyze_one(image_id):
    path = os.path.join(IMG_DIR, f"{image_id}.jpg")
    with open(path, "rb") as f:
        raw = f.read()
    md5 = hashlib.md5(raw).hexdigest()
    file_size = len(raw)

    with Image.open(BytesIO(raw)) as im:
        w, h = im.size
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)

    # Grayscale luminance
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)

    # Crop central 80% to avoid black circular dermoscope borders distorting sharpness/exposure
    ch0, ch1 = int(h * 0.10), int(h * 0.90)
    cw0, cw1 = int(w * 0.10), int(w * 0.90)
    center = gray[ch0:ch1, cw0:cw1]

    # 1. Laplacian variance on center crop (classic blur metric)
    lap = (
        center[:-2, 1:-1] + center[2:, 1:-1] +
        center[1:-1, :-2] + center[1:-1, 2:] -
        4.0 * center[1:-1, 1:-1]
    )
    lap_var = float(np.var(lap))

    # 2. Tenengrad gradient energy (Sobel-like mean squared gradient)
    gx = center[1:-1, 2:] - center[1:-1, :-2]
    gy = center[2:, 1:-1] - center[:-2, 1:-1]
    grad_energy = float(np.mean(gx * gx + gy * gy))

    # 3. Exposure / brightness / contrast / black vignette ratio
    mean_lum = float(np.mean(center))
    std_lum = float(np.std(center))
    dark_ratio = float(np.mean(gray < 15.0))       # full image dark/vignette pixels
    bright_ratio = float(np.mean(center > 245.0))  # center overexposed pixels
    # Color saturation (mean channel spread)
    color_spread = float(np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2)))

    # 4. Perceptual dHash (64-bit)
    dhash = compute_dhash(gray_u8, hash_size=8)

    return {
        "image_id": image_id,
        "file_size": file_size,
        "width": w,
        "height": h,
        "md5": md5,
        "dhash": f"{dhash:016x}",
        "dhash_int": dhash,
        "lap_var": round(lap_var, 3),
        "grad_energy": round(grad_energy, 3),
        "mean_lum": round(mean_lum, 2),
        "std_lum": round(std_lum, 2),
        "dark_ratio": round(dark_ratio, 4),
        "bright_ratio": round(bright_ratio, 4),
        "color_spread": round(color_spread, 2),
    }


def find_near_duplicates(df, max_hamming=4):
    """Find all pairs with dHash Hamming distance <= max_hamming using vectorized bitwise XOR."""
    hashes = df["dhash_int"].to_numpy(dtype=np.uint64)
    ids = df["image_id"].to_numpy()
    lesions = df["lesion_id"].to_numpy()
    dxs = df["dx"].to_numpy()
    n = len(hashes)

    # Precompute byte popcount lookup table
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    pairs = []
    # Chunked comparison to keep memory low (~10000 x 10000 uint64 is 800MB, chunk by 500 is 40MB)
    chunk = 500
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        h_chunk = hashes[i0:i1, None]  # (C, 1)
        xor = np.bitwise_xor(h_chunk, hashes[None, :])  # (C, N)
        # Popcount over 8 bytes
        dist = np.zeros(xor.shape, dtype=np.uint8)
        for shift in range(0, 64, 8):
            dist += popcount[(xor >> np.uint64(shift)) & np.uint64(0xFF)]

        rows, cols = np.where(dist <= max_hamming)
        for r, c in zip(rows, cols):
            gi = i0 + int(r)
            gj = int(c)
            if gi < gj:
                pairs.append({
                    "image_id_1": ids[gi],
                    "image_id_2": ids[gj],
                    "hamming_dist": int(dist[r, c]),
                    "same_md5": bool(df.iloc[gi]["md5"] == df.iloc[gj]["md5"]),
                    "lesion_id_1": lesions[gi],
                    "lesion_id_2": lesions[gj],
                    "same_lesion": bool(lesions[gi] == lesions[gj]),
                    "dx_1": dxs[gi],
                    "dx_2": dxs[gj],
                    "same_dx": bool(dxs[gi] == dxs[gj]),
                })
    return pd.DataFrame(pairs)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = pd.read_csv(META_CSV)
    print(f"Loaded metadata: {len(meta)} rows, {meta['lesion_id'].nunique()} unique lesions", flush=True)

    # 1. Metadata integrity checks
    print("\n=== [1] Metadata & Label Integrity ===", flush=True)
    print("Missing values:\n", meta.isna().sum().to_dict())
    print("Unknown sex:", int((meta["sex"] == "unknown").sum()), "| Unknown localization:", int((meta["localization"] == "unknown").sum()))
    print("Age min/max/zeros:", meta["age"].min(), meta["age"].max(), "zeros=", int((meta["age"] == 0).sum()))
    print("dx_type breakdown:\n", meta["dx_type"].value_counts().to_dict())

    # Check if any lesion_id maps to >1 dx
    lesion_dx_counts = meta.groupby("lesion_id")["dx"].nunique()
    conflicting_lesions = lesion_dx_counts[lesion_dx_counts > 1]
    print(f"Lesions with conflicting dx labels: {len(conflicting_lesions)}", flush=True)

    # Multi-image lesion statistics
    lesion_img_counts = meta.groupby("lesion_id")["image_id"].count()
    print(f"Lesions with 1 image: {int((lesion_img_counts == 1).sum())}, "
          f"2 images: {int((lesion_img_counts == 2).sum())}, "
          f"3+ images: {int((lesion_img_counts >= 3).sum())} (max={int(lesion_img_counts.max())})", flush=True)

    # 2. Image quality & hash analysis across all 10,015 images
    print("\n=== [2] Analyzing all 10,015 images (MD5, dHash, sharpness, exposure) ===", flush=True)
    image_ids = meta["image_id"].tolist()
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        records = list(ex.map(analyze_one, image_ids, chunksize=64))

    qdf = pd.DataFrame(records)
    full = meta.merge(qdf, on="image_id", how="left")

    # Exact MD5 duplicates
    md5_counts = full["md5"].value_counts()
    dup_md5s = md5_counts[md5_counts > 1]
    print(f"Exact MD5 duplicate groups: {len(dup_md5s)} (total redundant images: {int((dup_md5s - 1).sum())})", flush=True)

    # Near duplicates via dHash <= 4
    print("\n=== [3] Finding perceptual near-duplicates (dHash Hamming <= 4) ===", flush=True)
    dup_pairs = find_near_duplicates(full, max_hamming=4)
    print(f"Total near-duplicate pairs (Hamming <= 4): {len(dup_pairs)}", flush=True)
    if len(dup_pairs) > 0:
        print("  By Hamming dist:", dup_pairs["hamming_dist"].value_counts().sort_index().to_dict())
        print("  Same lesion:", int(dup_pairs["same_lesion"].sum()),
              "| Cross-lesion:", int((~dup_pairs["same_lesion"]).sum()))
        print("  Same dx:", int(dup_pairs["same_dx"].sum()),
              "| Conflicting dx:", int((~dup_pairs["same_dx"]).sum()))
        cross_conflict = dup_pairs[(~dup_pairs["same_lesion"]) | (~dup_pairs["same_dx"])]
        if len(cross_conflict) > 0:
            print("\n  Sample cross-lesion or conflicting-dx near-duplicates:")
            print(cross_conflict.sort_values(["same_dx", "hamming_dist"]).head(15).to_string(index=False))

    # 4. Quality outlier stats
    print("\n=== [4] Image Quality Distribution (Sharpness / Exposure / Vignette) ===", flush=True)
    for col in ["lap_var", "grad_energy", "mean_lum", "std_lum", "dark_ratio", "bright_ratio", "color_spread"]:
        q = full[col].quantile([0.001, 0.005, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]).to_dict()
        q_str = ", ".join(f"p{k*100:.1f}={v:.2f}" for k, v in q.items())
        print(f"  {col:12s}: {q_str}")

    print("\n  Top 15 lowest lap_var (blurriest candidates):")
    print(full.nsmallest(15, "lap_var")[["image_id", "lesion_id", "dx", "dx_type", "lap_var", "grad_energy", "mean_lum", "std_lum"]].to_string(index=False))

    print("\n  Top 10 darkest (lowest mean_lum):")
    print(full.nsmallest(10, "mean_lum")[["image_id", "lesion_id", "dx", "mean_lum", "std_lum", "dark_ratio", "lap_var"]].to_string(index=False))

    print("\n  Top 10 brightest / overexposed:")
    print(full.nlargest(10, "bright_ratio")[["image_id", "lesion_id", "dx", "mean_lum", "bright_ratio", "std_lum", "lap_var"]].to_string(index=False))

    # Save CSV reports
    full.drop(columns=["dhash_int"]).to_csv(os.path.join(OUT_DIR, "audit_metrics.csv"), index=False, encoding="utf-8-sig")
    dup_pairs.to_csv(os.path.join(OUT_DIR, "duplicate_pairs.csv"), index=False, encoding="utf-8-sig")
    print(f"\nSaved audit CSVs to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
