"""Download and extract only the official FF++ C23 Validation and Test splits.

Uses HTTP Range requests on the remote ZIP archive so we never store the full
17.9 GB archive or leak the 720 training IDs used to train DeepfakeBench weights.
"""

from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import os
import struct
import threading
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Dict, List, Set, Tuple

from tqdm import tqdm

HF_ZIP_URL = (
    "https://huggingface.co/datasets/bitmind/FaceForensicsC23/"
    "resolve/main/FaceForensics%2B%2B_C23.zip"
)
FFPP_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter")


class HTTPRangeReader(io.RawIOBase):
    """Minimal seekable HTTP-Range reader used to parse a remote ZIP directory."""

    def __init__(self, url: str, tail_bytes: int = 1_500_000) -> None:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.url = resp.geturl()
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0
        self.tail_start = max(0, self.size - tail_bytes)
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.tail_start}-{self.size - 1}"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.tail = resp.read()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == -1 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        if self.pos >= self.tail_start:
            start = self.pos - self.tail_start
            chunk = self.tail[start : start + n]
            self.pos += len(chunk)
            return chunk
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            chunk = resp.read()
        self.pos += len(chunk)
        return chunk


def load_split_sets(split_json: Path) -> Tuple[Set[str], Set[str]]:
    """Return (real_filenames, fake_filenames) for an official FF++ split JSON."""
    with open(split_json, "r", encoding="utf-8") as f:
        pairs = json.load(f)
    reals = {f"{a}.mp4" for a, b in pairs} | {f"{b}.mp4" for a, b in pairs}
    fakes = {f"{a}_{b}.mp4" for a, b in pairs} | {f"{b}_{a}.mp4" for a, b in pairs}
    return reals, fakes


def fetch_and_extract_member(
    final_url: str, info: zipfile.ZipInfo, dest_path: Path
) -> Tuple[str, bool, str]:
    """Download one ZIP entry via HTTP Range, decompress if needed, and verify CRC32."""
    if dest_path.exists() and dest_path.stat().st_size == info.file_size:
        return str(dest_path), True, "cached"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # Local file header is 30 bytes + filename + extra (typically <= 128 bytes total).
    # We fetch a slight padding margin before reading the exact local header fields.
    header_guess = 30 + len(info.filename.encode("utf-8")) + 256
    start = info.header_offset
    end = start + header_guess + info.compress_size
    req = urllib.request.Request(final_url, headers={"Range": f"bytes={start}-{end}"})

    with urllib.request.urlopen(req, timeout=60) as resp:
        blob = resp.read()

    if blob[:4] != b"PK\x03\x04":
        return str(dest_path), False, "bad local header signature"

    _, _, _, comp_method, _, _, _, _, _, fname_len, extra_len = struct.unpack(
        "<IHHHHHIIIHH", blob[:30]
    )
    data_start = 30 + fname_len + extra_len
    compressed = blob[data_start : data_start + info.compress_size]
    if len(compressed) != info.compress_size:
        return str(dest_path), False, "truncated payload"

    if comp_method == zipfile.ZIP_STORED:
        raw = compressed
    elif comp_method == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(compressed, -zlib.MAX_WBITS)
    else:
        return str(dest_path), False, f"unsupported compression {comp_method}"

    if (zlib.crc32(raw) & 0xFFFFFFFF) != info.CRC:
        return str(dest_path), False, "CRC32 mismatch"

    tmp_path = dest_path.with_suffix(".mp4.part")
    with open(tmp_path, "wb") as f:
        f.write(raw)
    os.replace(tmp_path, dest_path)
    return str(dest_path), True, "downloaded"


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_root = project_root / "data" / "ffpp_c23"
    splits_dir = data_root / "splits"

    val_reals, val_fakes = load_split_sets(splits_dir / "val.json")
    test_reals, test_fakes = load_split_sets(splits_dir / "test.json")

    print("[INFO] Reading remote ZIP central directory...")
    reader = HTTPRangeReader(HF_ZIP_URL)
    with zipfile.ZipFile(reader) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]

    tasks: List[Tuple[zipfile.ZipInfo, Path, Dict[str, str]]] = []
    for info in infos:
        parts = info.filename.split("/")
        if len(parts) < 3:
            continue
        category = parts[1]
        fname = parts[-1]

        if category == "real":
            if fname in val_reals:
                split = "val"
            elif fname in test_reals:
                split = "test"
            else:
                continue
            dest = data_root / split / "real" / fname
            meta = {
                "split": split,
                "label": "0",
                "label_name": "REAL",
                "method": "original",
                "source_id": fname.replace(".mp4", ""),
                "rel_path": str(dest.relative_to(project_root)),
            }
            tasks.append((info, dest, meta))

        elif category == "fake" and len(parts) == 4:
            method = parts[2]
            if method not in FFPP_METHODS:
                continue
            if fname in val_fakes:
                split = "val"
            elif fname in test_fakes:
                split = "test"
            else:
                continue
            dest = data_root / split / "fake" / method / fname
            meta = {
                "split": split,
                "label": "1",
                "label_name": "FAKE",
                "method": method,
                "source_id": fname.split("_")[0],
                "rel_path": str(dest.relative_to(project_root)),
            }
            tasks.append((info, dest, meta))

    total_gb = sum(t[0].file_size for t in tasks) / (1024**3)
    print(f"[INFO] Downloading {len(tasks)} Val+Test videos ({total_gb:.2f} GiB)...")

    failures: List[Tuple[str, str]] = []
    lock = threading.Lock()

    def worker(item: Tuple[zipfile.ZipInfo, Path, Dict[str, str]]) -> None:
        info, dest, _ = item
        for attempt in range(3):
            try:
                path, ok, msg = fetch_and_extract_member(reader.url, info, dest)
                if ok:
                    return
                last_err = msg
            except Exception as exc:
                last_err = str(exc)
        with lock:
            failures.append((info.filename, last_err))

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        list(tqdm(pool.map(worker, tasks), total=len(tasks), desc="Extracting FF++"))

    if failures:
        print(f"[WARN] {len(failures)} files failed:")
        for f_name, err in failures[:10]:
            print(f"  - {f_name}: {err}")
        raise SystemExit(1)

    meta_path = data_root / "metadata.csv"
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "label", "label_name", "method", "source_id", "rel_path"],
        )
        writer.writeheader()
        for _, _, meta in sorted(tasks, key=lambda x: (x[2]["split"], x[2]["label"], x[2]["rel_path"])):
            writer.writerow(meta)

    print(f"[DONE] Extracted {len(tasks)} videos and wrote {meta_path}")


if __name__ == "__main__":
    main()
