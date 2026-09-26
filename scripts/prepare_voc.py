# -*- coding: utf-8 -*-
"""Convert the raw VOC2007 / VOC2012 data into the YOLO training format.

Standard split, matching the official VOC ImageSets:
    train : VOC2007 trainval (5011) + VOC2012 trainval (11540) = 16551 images
    val   : VOC2007 test   (4952) images

Images can share an id between 2007 and 2012 and would overwrite each other, so training
images get a prefix:
    2012 -> "12_<id>", 2007 -> "07_<id>".
The val split comes only from VOC2007 test and needs no prefix.

Output layout (--out):
    images/{train,val}/<name>.jpg
    labels/{train,val}/<name>.txt       (YOLO: cls cx cy w h, coordinates in [0,1])
    train.txt / val.txt                 one absolute path per line

Note: ultralytics BaseDataset.get_img_files only rewrites lines starting with "./" from
relative to absolute (see ultralytics/data/base.py); all other lines are used as-is, so a
relative path would be resolved against the current working directory. Absolute paths are
written here to keep training independent of the launch directory.
"""
import argparse
import os
import shutil
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

# Project root (this script lives in scripts/, so go up two levels)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLASS_NAMES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep",
    "sofa", "train", "tvmonitor",
]
NAME2ID = {c: i for i, c in enumerate(CLASS_NAMES)}


def read_ids(devkit, year, split):
    """Read the sample ids from <year>/ImageSets/Main/<split>.txt.

    year is the full directory name (e.g. "VOC2012"), matching the
    os.path.join(devkit, yr, ...) calls below.
    """
    p = os.path.join(devkit, year, "ImageSets", "Main", f"{split}.txt")
    with open(p) as f:
        return [line.strip() for line in f if line.strip()]


def img_size(jpg_path):
    with Image.open(jpg_path) as im:
        return im.size  # (w, h)


def xml_to_yolo(ann_xml, jpg_path, out_label):
    """Convert a VOC XML annotation into YOLO txt format (always rewritten, never skipped).

    Only difficult objects are filtered out; truncated ones are kept. The official VOC
    detection protocol excludes difficult objects from scoring entirely (they count as
    neither a hit nor a false positive), while truncated objects are still evaluated.
    Over half of the objects in VOC are marked truncated=1 (52.2% on 2007 test), so
    filtering both would leave 1531/4952 val images and 5163/16551 train images with no
    annotations at all, discarding half of the supervision. ultralytics cannot read the
    VOC difficult flag, so it has to be handled here during conversion.

    Labels are deliberately excluded from --skip-existing: they are derived straight from
    the XML, are small, and cost far less to rebuild than copying an image, while skipping
    them would keep stale labels after any fix to the rule above (which is how a batch of
    labels with 31% empty files survived in the past). Image copies stay skippable.
    """
    W, H = img_size(jpg_path)
    tree = ET.parse(ann_xml)
    root = tree.getroot()
    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in NAME2ID:
            continue
        try:
            if int(obj.find("difficult").text):
                continue
        except (AttributeError, TypeError, ValueError):
            pass
        box = obj.find("bndbox")
        xmin = float(box.find("xmin").text)
        ymin = float(box.find("ymin").text)
        xmax = float(box.find("xmax").text)
        ymax = float(box.find("ymax").text)
        cx = ((xmin + xmax) / 2) / W
        cy = ((ymin + ymax) / 2) / H
        w = max((xmax - xmin) / W, 1e-6)
        h = max((ymax - ymin) / H, 1e-6)
        lines.append(f"{NAME2ID[name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    with open(out_label, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def make_job(devkit, year, img_id, dst_id, out, split, skip_img):
    """Build the job tuple for one sample; it is passed to a process pool map, so it must
    be picklable plain data.
    """
    return (os.path.join(devkit, year, "JPEGImages", f"{img_id}.jpg"),
            os.path.join(devkit, year, "Annotations", f"{img_id}.xml"),
            os.path.join(out, "images", split, f"{dst_id}.jpg"),
            os.path.join(out, "labels", split, f"{dst_id}.txt"),
            skip_img)


def process_one(job):
    """Copy one image and build its label; an existing image is left alone when skipping.

    Top-level function so ProcessPoolExecutor can pickle it.
    """
    src_jpg, src_xml, dst_img, dst_label, skip_img = job
    if not (skip_img and os.path.exists(dst_img)):
        shutil.copy(src_jpg, dst_img)
    xml_to_yolo(src_xml, src_jpg, dst_label)
    return dst_img


def run_jobs(jobs, workers, tag):
    """Run every job with the given number of workers (serial when workers <= 1); returns
    the destination image paths.
    """
    out = []
    if workers <= 1:
        for n, j in enumerate(jobs, 1):
            out.append(process_one(j))
            if n % 5000 == 0:
                print(f"  [{tag}] {n}/{len(jobs)}")
        return out
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n, p in enumerate(ex.map(process_one, jobs, chunksize=64), 1):
            out.append(p)
            if n % 5000 == 0:
                print(f"  [{tag}] {n}/{len(jobs)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "data", "datasets", "VOC"),
                    help="VOC root containing VOCdevkit, as produced by download_data.py")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "yolo"),
                    help="output directory for the YOLO data (defaults to data/yolo inside the project)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do not copy images that already exist; labels are always rebuilt with the current rules")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1),
                    help="number of worker processes (default min(8, CPU count)); 1 runs serially. "
                         "Copying 20k+ JPEGs and parsing as many XML files is pure CPU/IO work, "
                         "and a single process would keep one core busy for a long time.")
    args = ap.parse_args()

    # Use absolute paths so train.txt/val.txt do not depend on the caller's CWD
    args.root = os.path.abspath(args.root)
    args.out = os.path.abspath(args.out)

    devkit = os.path.join(args.root, "VOCdevkit")
    for d in ("train", "val"):
        os.makedirs(os.path.join(args.out, "images", d), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", d), exist_ok=True)

    # ---------- build jobs: train = VOC2012 trainval + VOC2007 trainval ----------
    jobs_train = []
    for yr, prefix in (("VOC2012", "12"), ("VOC2007", "07")):
        for i in read_ids(devkit, yr, "trainval"):
            jobs_train.append(make_job(devkit, yr, i, f"{prefix}_{i}",
                                       args.out, "train", args.skip_existing))
    jobs_val = [make_job(devkit, "VOC2007", i, i, args.out, "val", args.skip_existing)
                for i in read_ids(devkit, "VOC2007", "test")]

    print(f"workers {args.jobs}; jobs to run: train {len(jobs_train)} + val {len(jobs_val)}")
    tr = run_jobs(jobs_train, args.jobs, "train")
    with open(os.path.join(args.out, "train.txt"), "w") as f:
        f.write("\n".join(tr) + "\n")
    print(f"[train] done, {len(tr)} images")

    vl = run_jobs(jobs_val, args.jobs, "val")
    with open(os.path.join(args.out, "val.txt"), "w") as f:
        f.write("\n".join(vl) + "\n")
    print(f"[val] done, {len(vl)} images")

    print("Data preparation complete. Output directory:", args.out)


if __name__ == "__main__":
    main()