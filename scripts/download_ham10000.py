import os
import time
import shutil
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DEST = os.path.join(REPO_ROOT, "公开数据集", "HAM10000")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def download_small(url, out_path, fallback_url=None):
    for u in [url, fallback_url]:
        if not u:
            continue
        try:
            r = requests.get(u, headers=HEADERS, timeout=30, stream=True)
            r.raise_for_status()
            tmp = out_path + ".tmp"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp, out_path)
            print(f"[OK] {os.path.basename(out_path)} ({os.path.getsize(out_path):,} bytes)", flush=True)
            return
        except Exception as e:
            print(f"[WARN] Failed {u}: {e}", flush=True)
    raise RuntimeError(f"Failed to download {out_path}")


def download_range_part(url, part_path, start, end, progress_state, lock):
    expected = end - start + 1
    for attempt in range(1, 8):
        try:
            existing = os.path.getsize(part_path) if os.path.exists(part_path) else 0
            if existing == expected:
                return True
            if existing > expected:
                os.remove(part_path)
                existing = 0

            cur_start = start + existing
            req_headers = dict(HEADERS)
            req_headers["Range"] = f"bytes={cur_start}-{end}"

            with requests.get(url, headers=req_headers, stream=True, timeout=(15, 60)) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                mode = "ab" if existing > 0 and r.status_code == 206 else "wb"
                if mode == "wb" and existing > 0:
                    with lock:
                        progress_state["done"] -= existing
                with open(part_path, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            with lock:
                                progress_state["done"] += len(chunk)

            if os.path.getsize(part_path) == expected:
                return True
        except Exception as e:
            print(f"[RETRY] {os.path.basename(part_path)} attempt {attempt}: {e}", flush=True)
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Part failed after retries: {part_path}")


def download_large_parallel(url, out_path, num_parts=16, max_workers=8):
    head = requests.head(url, headers=HEADERS, allow_redirects=True, timeout=15)
    head.raise_for_status()
    total_size = int(head.headers["Content-Length"])

    if os.path.exists(out_path) and os.path.getsize(out_path) == total_size:
        print(f"[SKIP] {os.path.basename(out_path)} already complete ({total_size:,} bytes)", flush=True)
        return

    parts_dir = out_path + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    part_size = total_size // num_parts
    ranges = []
    for i in range(num_parts):
        s = i * part_size
        e = (total_size - 1) if i == num_parts - 1 else (s + part_size - 1)
        ranges.append((os.path.join(parts_dir, f"part_{i:02d}"), s, e))

    already = sum(os.path.getsize(p) for p, s, e in ranges if os.path.exists(p) and os.path.getsize(p) <= (e - s + 1))
    progress_state = {"done": already}
    lock = threading.Lock()
    stop_evt = threading.Event()
    t0 = time.time()

    def reporter():
        while not stop_evt.wait(10):
            with lock:
                done = progress_state["done"]
            elapsed = max(time.time() - t0, 0.1)
            speed = (done - already) / elapsed / 1024 / 1024
            print(f"[PROGRESS] {done/1024/1024:.1f}/{total_size/1024/1024:.1f} MB ({done*100/total_size:.1f}%) | {speed:.2f} MB/s", flush=True)

    rep_thread = threading.Thread(target=reporter, daemon=True)
    rep_thread.start()

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(download_range_part, url, p, s, e, progress_state, lock) for p, s, e in ranges]
            for fut in as_completed(futs):
                fut.result()
    finally:
        stop_evt.set()
        rep_thread.join(timeout=2)

    tmp_out = out_path + ".merging"
    with open(tmp_out, "wb") as w:
        for p, _, _ in ranges:
            with open(p, "rb") as r:
                shutil.copyfileobj(r, w, length=1024 * 1024 * 4)

    if os.path.getsize(tmp_out) != total_size:
        raise RuntimeError("Merged file size mismatch!")
    os.replace(tmp_out, out_path)
    shutil.rmtree(parts_dir, ignore_errors=True)
    print(f"[OK] Downloaded & merged {out_path} ({total_size:,} bytes)", flush=True)


def main():
    p = argparse.ArgumentParser(description="Download HAM10000 from official ISIC S3 + Hugging Face metadata")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DEST)
    args = p.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)

    download_small(
        "https://huggingface.co/datasets/marmal88/skin_cancer/resolve/main/HAM10000_metadata.csv",
        os.path.join(args.data_dir, "HAM10000_metadata.csv"),
        fallback_url="https://hf-mirror.com/datasets/marmal88/skin_cancer/resolve/main/HAM10000_metadata.csv",
    )
    download_small(
        "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_GroundTruth.zip",
        os.path.join(args.data_dir, "ISIC2018_Task3_Training_GroundTruth.zip"),
    )
    download_small(
        "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_LesionGroupings.csv",
        os.path.join(args.data_dir, "ISIC2018_Task3_Training_LesionGroupings.csv"),
    )
    download_large_parallel(
        "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_Input.zip",
        os.path.join(args.data_dir, "ISIC2018_Task3_Training_Input.zip"),
    )


if __name__ == "__main__":
    main()
