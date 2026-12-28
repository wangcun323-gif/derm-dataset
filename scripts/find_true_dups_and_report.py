import os
import html
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(REPO_ROOT, "公开数据集", "HAM10000")
IMG_DIR = os.path.join(BASE_DIR, "images")
OUT_DIR = os.path.join(BASE_DIR, "cleaning_report")
AUDIT_CSV = os.path.join(OUT_DIR, "audit_metrics.csv")


def load_thumb_vec(image_id):
    p = os.path.join(IMG_DIR, f"{image_id}.jpg")
    with Image.open(p) as im:
        arr = np.asarray(im.convert("RGB").resize((24, 18), Image.Resampling.BILINEAR), dtype=np.float32)
    return arr.reshape(-1)  # 24*18*3 = 1296 dims


def find_true_near_duplicates(df, mae_thresh=4.0):
    """Find true pixel-level near-duplicate pairs via 24x18 RGB MAE (mean abs pixel diff in [0,255])."""
    ids = df["image_id"].tolist()
    print(f"Loading 24x18 RGB thumbnails for {len(ids)} images...", flush=True)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        vecs = list(ex.map(load_thumb_vec, ids, chunksize=128))
    X = np.stack(vecs, axis=0)  # (N, 1296), float32

    # First filter quickly by squared L2 distance:
    # Since MAE <= T implies L2^2 = sum(|d|^2) >= D * MAE^2, wait: we want upper bound on L2^2?
    # Better: Cauchy-Schwarz: MAE <= RMSE = sqrt(L2^2 / D). If RMSE <= T*1.8, L2^2 <= D*(1.8*T)^2.
    # Actually we can just compute exact L2^2 matrix via BLAS (X @ X.T) in 0.5 seconds!!
    sq_norms = np.sum(X * X, axis=1, keepdims=True)
    # dist2 = sq_norms + sq_norms.T - 2 * X @ X.T
    print("Computing exact pairwise RMSE via BLAS matrix multiply...", flush=True)
    D = X.shape[1]
    rmse_thresh = 8.0  # pixel RMSE <= 8 / 255 is very similar
    dist2_thresh = D * (rmse_thresh ** 2)

    pairs = []
    lesions = df["lesion_id"].to_numpy()
    dxs = df["dx"].to_numpy()
    md5s = df["md5"].to_numpy()
    dx_types = df["dx_type"].to_numpy()

    chunk = 1000
    n = len(ids)
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        Xc = X[i0:i1]
        d2 = sq_norms[i0:i1] + sq_norms.T - 2.0 * (Xc @ X.T)
        d2 = np.maximum(d2, 0.0)
        rows, cols = np.where(d2 <= dist2_thresh)
        for r, c in zip(rows, cols):
            gi = i0 + int(r)
            gj = int(c)
            if gi < gj:
                rmse = float(np.sqrt(d2[r, c] / D))
                mae = float(np.mean(np.abs(X[gi] - X[gj])))
                if mae <= mae_thresh or rmse <= 6.0:
                    pairs.append({
                        "image_id_1": ids[gi],
                        "image_id_2": ids[gj],
                        "rgb_mae": round(mae, 3),
                        "rgb_rmse": round(rmse, 3),
                        "same_md5": bool(md5s[gi] == md5s[gj]),
                        "lesion_id_1": lesions[gi],
                        "lesion_id_2": lesions[gj],
                        "same_lesion": bool(lesions[gi] == lesions[gj]),
                        "dx_1": dxs[gi],
                        "dx_2": dxs[gj],
                        "dx_type_1": dx_types[gi],
                        "dx_type_2": dx_types[gj],
                        "same_dx": bool(dxs[gi] == dxs[gj]),
                    })

    pdf = pd.DataFrame(pairs)
    if len(pdf) > 0:
        pdf = pdf.sort_values(["same_md5", "rgb_mae"], ascending=[False, True]).reset_index(drop=True)
    return pdf


def make_contact_sheet(items, out_png, cols=5, thumb_w=240, thumb_h=180, caption_h=34):
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + caption_h)), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (img_id, line1, line2) in enumerate(items):
        r, c = divmod(idx, cols)
        x, y = c * thumb_w, r * (thumb_h + caption_h)
        p = os.path.join(IMG_DIR, f"{img_id}.jpg")
        with Image.open(p) as im:
            im = im.convert("RGB").resize((thumb_w - 4, thumb_h - 4), Image.Resampling.BILINEAR)
            canvas.paste(im, (x + 2, y + 2))
        draw.text((x + 4, y + thumb_h + 2), line1[:34], fill=(240, 240, 240))
        draw.text((x + 4, y + thumb_h + 16), line2[:34], fill=(160, 210, 255))
    canvas.save(out_png, quality=88)


def build_html_report(df, true_dups, out_html):
    def img_card(row, badge=""):
        rel_src = f"../images/{row['image_id']}.jpg"
        return f"""
        <div class="card">
          <img src="{rel_src}" loading="lazy" alt="{row['image_id']}">
          <div class="meta">
            <b>{row['image_id']}</b> <span class="tag">{row['dx']}</span> <span class="sub">{row['dx_type']}</span><br>
            lesion: {row['lesion_id']}<br>
            lap_var={row['lap_var']} | grad={row['grad_energy']} | lum={row['mean_lum']} | std={row['std_lum']}
            {f'<br><span class="warn">{html.escape(badge)}</span>' if badge else ''}
          </div>
        </div>"""

    dup_html_parts = []
    for _, r in true_dups.head(40).iterrows():
        cls = "conflict" if not r["same_dx"] else ("cross" if not r["same_lesion"] else "same")
        flag = "MD5完全相同" if r["same_md5"] else f"MAE={r['rgb_mae']}, RMSE={r['rgb_rmse']}"
        label_status = "⚠️ 标签冲突！" if not r["same_dx"] else ("⚠️ 跨 lesion_id 重复" if not r["same_lesion"] else "同 lesion_id 近重复")
        dup_html_parts.append(f"""
        <div class="pair {cls}">
          <div class="pair-head"><b>{flag}</b> — {label_status}</div>
          <div class="pair-imgs">
            <div><img src="../images/{r['image_id_1']}.jpg" loading="lazy"><br>{r['image_id_1']} ({r['lesion_id_1']}, <b>{r['dx_1']}</b>, {r['dx_type_1']})</div>
            <div><img src="../images/{r['image_id_2']}.jpg" loading="lazy"><br>{r['image_id_2']} ({r['lesion_id_2']}, <b>{r['dx_2']}</b>, {r['dx_type_2']})</div>
          </div>
        </div>""")

    blur_cards = "".join(img_card(r) for _, r in df.nsmallest(30, "lap_var").iterrows())
    low_std_cards = "".join(img_card(r) for _, r in df.nsmallest(20, "std_lum").iterrows())
    dark_cards = "".join(img_card(r) for _, r in df.nsmallest(15, "mean_lum").iterrows())
    bright_cards = "".join(img_card(r) for _, r in df.nlargest(15, "bright_ratio").iterrows())

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>HAM10000 数据清洗可视化复核报告</title>
<style>
  body {{ font-family: "Microsoft YaHei", sans-serif; background: #121418; color: #e6e9ef; margin: 20px; }}
  h1, h2 {{ color: #7cc4ff; }}
  .summary {{ background: #1c2028; padding: 14px 18px; border-radius: 8px; margin-bottom: 20px; line-height: 1.8; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 12px; }}
  .card {{ background: #1c2028; border-radius: 8px; padding: 8px; border: 1px solid #2c3340; }}
  .card img {{ width: 100%; border-radius: 4px; display: block; }}
  .meta {{ font-size: 12px; margin-top: 6px; line-height: 1.5; color: #cbd2df; }}
  .tag {{ background: #2d5a88; color: #fff; padding: 1px 6px; border-radius: 4px; font-weight: bold; }}
  .sub {{ color: #9aa5b8; }}
  .pairs {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 12px; }}
  .pair {{ background: #1c2028; border-radius: 8px; padding: 10px; border: 1px solid #2c3340; }}
  .pair.conflict {{ border-color: #ff5555; }}
  .pair.cross {{ border-color: #ffaa33; }}
  .pair-head {{ margin-bottom: 8px; font-size: 13px; }}
  .pair-imgs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 12px; }}
  .pair-imgs img {{ width: 100%; border-radius: 4px; }}
</style>
</head>
<body>
<h1>HAM10000 数据清洗可视化复核报告</h1>
<div class="summary">
  <b>总样本数：</b>10,015 张（7,470 个独立病灶 <code>lesion_id</code>）<br>
  <b>MD5 完全重复对：</b>{int(true_dups['same_md5'].sum()) if len(true_dups) else 0} 对<br>
  <b>视觉像素级近重复对（MAE≤4 或 RMSE≤6）：</b>{len(true_dups)} 对
  （其中跨 lesion_id：{int((~true_dups['same_lesion']).sum()) if len(true_dups) else 0} 对，标签冲突：{int((~true_dups['same_dx']).sum()) if len(true_dups) else 0} 对）
</div>

<h2>1. 完全重复与像素级近重复样本对（前 40 对）</h2>
<div class="pairs">{''.join(dup_html_parts) if dup_html_parts else '<p>无</p>'}</div>

<h2>2. 疑似最模糊图像 Top 30（按中心区域 Laplacian Variance 升序）</h2>
<div class="grid">{blur_cards}</div>

<h2>3. 疑似极低对比度图像 Top 20（按中心区域亮度标准差 std_lum 升序）</h2>
<div class="grid">{low_std_cards}</div>

<h2>4. 最暗图像 Top 15（按 mean_lum 升序 — 注意区分深色黑色素瘤）</h2>
<div class="grid">{dark_cards}</div>

<h2>5. 过曝/高光比例最高 Top 15（按 bright_ratio 降序）</h2>
<div class="grid">{bright_cards}</div>
</body>
</html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(page)


def main():
    df = pd.read_csv(AUDIT_CSV)

    # 1. Inspect exact MD5 duplicates in detail
    print("=== Exact MD5 Duplicate Groups ===", flush=True)
    md5_counts = df["md5"].value_counts()
    for md5_val in md5_counts[md5_counts > 1].index:
        sub = df[df["md5"] == md5_val][["image_id", "lesion_id", "dx", "dx_type", "age", "sex", "localization", "file_size"]]
        print(sub.to_string(index=False))
        print("-" * 60)

    # 2. True pixel-level near duplicates
    true_dups = find_true_near_duplicates(df, mae_thresh=4.0)
    out_dup_csv = os.path.join(OUT_DIR, "true_near_duplicates.csv")
    true_dups.to_csv(out_dup_csv, index=False, encoding="utf-8-sig")

    print(f"\n=== True Pixel Near-Duplicates (MAE<=4.0 or RMSE<=6.0) ===", flush=True)
    print(f"Total pairs: {len(true_dups)}")
    if len(true_dups) > 0:
        print(f"  Exact MD5: {int(true_dups['same_md5'].sum())}")
        print(f"  Same lesion: {int(true_dups['same_lesion'].sum())} | Cross lesion: {int((~true_dups['same_lesion']).sum())}")
        print(f"  Same dx: {int(true_dups['same_dx'].sum())} | Conflicting dx: {int((~true_dups['same_dx']).sum())}")
        print("\nTop 25 closest pairs:")
        print(true_dups.head(25).to_string(index=False))
        cross = true_dups[~true_dups["same_lesion"]]
        if len(cross) > 0:
            print(f"\nAll cross-lesion near-duplicates (up to 25 of {len(cross)}):")
            print(cross.head(25).to_string(index=False))

    # 3. Generate contact sheets for quick AI & human inspection
    blur_items = [
        (r["image_id"], f"{r['image_id']} ({r['dx']}/{r['dx_type']})", f"lap={r['lap_var']} grad={r['grad_energy']} std={r['std_lum']}")
        for _, r in df.nsmallest(20, "lap_var").iterrows()
    ]
    make_contact_sheet(blur_items, os.path.join(OUT_DIR, "sheet_blur_top20.jpg"), cols=5)

    extreme_items = [
        (r["image_id"], f"DARK {r['image_id']} ({r['dx']})", f"lum={r['mean_lum']} dark={r['dark_ratio']}")
        for _, r in df.nsmallest(5, "mean_lum").iterrows()
    ] + [
        (r["image_id"], f"BRIGHT {r['image_id']} ({r['dx']})", f"lum={r['mean_lum']} br={r['bright_ratio']}")
        for _, r in df.nlargest(5, "bright_ratio").iterrows()
    ] + [
        (r["image_id"], f"LOWSTD {r['image_id']} ({r['dx']})", f"std={r['std_lum']} lap={r['lap_var']}")
        for _, r in df.nsmallest(5, "std_lum").iterrows()
    ]
    make_contact_sheet(extreme_items, os.path.join(OUT_DIR, "sheet_exposure_lowstd.jpg"), cols=5)

    # 4. Generate HTML visual report
    out_html = os.path.join(OUT_DIR, "review.html")
    build_html_report(df, true_dups, out_html)
    print(f"\nGenerated HTML review report: {out_html}", flush=True)


if __name__ == "__main__":
    main()
