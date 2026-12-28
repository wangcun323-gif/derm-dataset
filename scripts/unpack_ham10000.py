import os
import zipfile
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "公开数据集", "HAM10000")


def main():
    p = argparse.ArgumentParser(description="Unpack ISIC2018_Task3_Training_Input.zip into <data-dir>/images/")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="HAM10000 directory")
    p.add_argument("--zip-path", type=str, default=None, help="Path to ISIC2018_Task3_Training_Input.zip")
    args = p.parse_args()

    zip_path = args.zip_path or os.path.join(args.data_dir, "ISIC2018_Task3_Training_Input.zip")
    img_dir = os.path.join(args.data_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Zip file not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        jpgs = [m for m in zf.infolist() if m.filename.lower().endswith(".jpg") and not m.is_dir()]
        print(f"Found {len(jpgs)} .jpg images in {zip_path}. Extracting to {img_dir}...", flush=True)
        extracted = 0
        for m in jpgs:
            out_path = os.path.join(img_dir, os.path.basename(m.filename))
            if not os.path.exists(out_path) or os.path.getsize(out_path) != m.file_size:
                with zf.open(m) as src, open(out_path, "wb") as dst:
                    dst.write(src.read())
                extracted += 1

    total_on_disk = sum(1 for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))
    print(f"Done! Newly extracted: {extracted} | Total .jpg in images/: {total_on_disk}", flush=True)
    if total_on_disk != 10015:
        print(f"[WARN] Expected 10015 images, found {total_on_disk}. Please verify zip integrity.")


if __name__ == "__main__":
    main()
