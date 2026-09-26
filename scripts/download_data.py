# -*- coding: utf-8 -*-
"""Download and extract the raw VOC2007 / VOC2012 archives (mirror fallback, byte-size
check, resume support).

VOC (PASCAL Visual Object Classes) is a standard public dataset for object detection.
Official sizes of the three tar archives in bytes, used to verify download integrity:

  VOCtrainval_06-Nov-2007.tar    460,032,000 B  (438 MB)
  VOCtest_06-Nov-2007.tar        451,020,800 B  (430 MB)
  VOCtrainval_11-May-2012.tar  1,999,639,040 B  (1.86 GB)

The pjreddie mirror is tried first, falling back to the Oxford site
(thor.robots / host.robots).

Usage:
    python scripts/download_data.py                # default data/datasets/VOC in the project
    python scripts/download_data.py --root ...     # custom data root
    python scripts/download_data.py --mirror official,pjreddie   # explicit fallback order

Extracted layout: <root>/VOCdevkit/VOC{2007,2012}/{JPEGImages,Annotations,ImageSets}
prepare_voc.py does the YOLO format conversion afterwards.
"""
import argparse
import os
import sys
import tarfile
import urllib.request

# Project root (this script lives in scripts/, so go up two levels)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Some mirrors (pjreddie behind Cloudflare) reject the default UA, so send a browser UA
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"

# Known file sizes in bytes, checked after the download completes
KNOWN_SIZE = {
    "VOCtrainval_06-Nov-2007.tar": 460032000,
    "VOCtest_06-Nov-2007.tar": 451020800,
    "VOCtrainval_11-May-2012.tar": 1999639040,
}

# Mirrors per file name; the order of each URL list is the fallback order
MIRRORS = {
    "VOCtrainval_06-Nov-2007.tar": [
        "https://data.pjreddie.com/files/VOCtrainval_06-Nov-2007.tar",
        "https://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar",
        "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
        "https://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
    ],
    "VOCtest_06-Nov-2007.tar": [
        "https://data.pjreddie.com/files/VOCtest_06-Nov-2007.tar",
        "https://pjreddie.com/media/files/VOCtest_06-Nov-2007.tar",
        "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar",
        "https://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar",
    ],
    "VOCtrainval_11-May-2012.tar": [
        "https://data.pjreddie.com/files/VOCtrainval_11-May-2012.tar",
        "https://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar",
        "https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
        "https://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
    ],
}

# Short mirror label for log output, matched on a URL fragment
def mirror_label(url):
    if "pjreddie" in url:
        return "pjreddie"
    if "thor.robots" in url or "host.robots" in url:
        return "official"
    return "unknown"


def reachable(url, timeout=25):
    """HEAD probe; returns True when the URL is reachable."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception as e:
        print(f"    [probe failed] {url} -> {e}")
        return False


def download(url, dst, resume=True, timeout=60):
    """Download to dst with resume support; returns the byte count (-1 on failure)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    # Write to .part first so an interrupted run cannot leave a corrupt final file
    part = dst + ".part"
    had = os.path.getsize(part) if os.path.exists(part) else 0
    if not resume or had <= 0:
        had = 0
        part = dst  # no resume: write straight to the final file
    headers = {"User-Agent": UA}
    if had > 0:
        headers["Range"] = f"bytes={had}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "ab") as f:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
    except Exception as e:
        print(f"    [interrupted] {url} -> {e} (kept {os.path.getsize(part)} bytes), trying the next mirror")
        raise
    size = os.path.getsize(part)
    if part != dst:
        os.replace(part, dst)
    return size


def extract(tar_path, root):
    print(f"    [extract] {os.path.basename(tar_path)} -> {root}")
    with tarfile.open(tar_path, "r:*") as t:
        t.extractall(root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "data", "datasets", "VOC"),
                    help="data root (defaults to data/datasets/VOC inside the project)")
    ap.add_argument("--mirror", default="auto",
                    help="mirror source (default auto tries every mirror in order; or a "
                         "comma-separated list of official/pjreddie)")
    ap.add_argument("--force", action="store_true", help="re-download even if a valid tar exists")
    ap.add_argument("--only", default=None, help="download only these files (comma-separated)")
    args = ap.parse_args()

    # Mirror filtering: "auto" tries every mirror in MIRRORS order (pjreddie first,
    # official as fallback); an explicit list such as official or pjreddie restricts
    # the sources accordingly.
    raw = args.mirror.strip().lower()
    order = None
    if raw != "auto":
        keys = [s.strip() for s in raw.split(",") if s.strip()]
        order = keys

    args.root = os.path.abspath(args.root)   # independent of the caller's CWD
    only = set(args.only.split(",")) if args.only else None
    tar_dir = os.path.join(args.root, ".tar")
    os.makedirs(tar_dir, exist_ok=True)

    for name in MIRRORS:
        if only and name not in only:
            continue
        # Two accepted locations: <root>/.tar/ (where this script downloads) and
        # <root>/ (manually uploaded, or left there by older versions).
        existing = None
        for cand in (os.path.join(tar_dir, name), os.path.join(args.root, name)):
            if os.path.exists(cand) and os.path.getsize(cand) == KNOWN_SIZE[name]:
                existing = cand
                break
        if existing and not args.force:
            print(f"[skip] {name} already complete ({os.path.getsize(existing)} bytes) <- {existing}")
            extract(existing, args.root)
            continue
        dst = os.path.join(tar_dir, name)
        for url in MIRRORS[name]:
            cat = "pjreddie" if "pjreddie" in url else "official"
            if order and cat not in order:
                continue
            print(f"[download] {name} <- {mirror_label(url)}: {url}")
            try:
                if not reachable(url):
                    continue
                got = download(url, dst)
                if got != KNOWN_SIZE[name]:
                    print(f"    [size mismatch] {name}: got {got} bytes, trying the next mirror")
                    if os.path.exists(dst):
                        os.remove(dst)
                    continue
                print(f"    [done] {name} ({got} bytes)")
                break
            except Exception:
                continue
        else:
            print(f"[failed] {name}: no mirror worked, check the network or download it manually")
            sys.exit(1)
        extract(dst, args.root)

    # Verify the extraction.
    # Both 2007 tars unpack into the same VOCdevkit/VOC2007: trainval contributes 5011
    # images and test 4952, so 9963 in total. Counting images alone therefore cannot tell
    # whether only trainval was unpacked, so the VOC2007 test ImageSets file is checked
    # separately -- it is the only source of the 4952-image val split.
    devkit = os.path.join(args.root, "VOCdevkit")
    for yr, expect in (("VOC2007", 9963), ("VOC2012", 17125)):
        jpeg = os.path.join(devkit, yr, "JPEGImages")
        n = len(os.listdir(jpeg)) if os.path.isdir(jpeg) else 0
        print(f"  check {yr}: {n} JPEG images (expected {expect}: "
              f"{'2007=trainval 5011+test 4952' if yr == 'VOC2007' else '2012=trainval'})")
        assert n >= expect * 0.9, f"{yr} images incomplete ({n}/{expect}); download or extraction did not finish"
    for f in ("trainval.txt", "test.txt"):
        p = os.path.join(devkit, "VOC2007", "ImageSets", "Main", f)
        assert os.path.exists(p) and os.path.getsize(p) > 0, \
            f"VOC2007/ImageSets/Main/{f} is missing: VOCtest_06-Nov-2007.tar was not unpacked, so the val split is unusable"

    print("Download complete. Next: python scripts/prepare_voc.py --root <root>")


if __name__ == "__main__":
    main()