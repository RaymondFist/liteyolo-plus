# -*- coding: utf-8 -*-
"""Resolve the paths inside a dataset yaml file.

ultralytics' check_det_dataset does not resolve a relative `path` against the
directory that holds the yaml. In ultralytics/data/utils.py it does:

    path = Path(data.get("path") or Path(data.get("yaml_file", "")).parent)
    if not path.exists() and not path.is_absolute():
        path = (DATASETS_DIR / path).resolve()      # relative to the global datasets_dir

A relative path is therefore first tested against the current working
directory and, if it does not exist there, falls back to the global
datasets_dir. With `path: ../data/yolo` a run launched from the project root
ends up outside the project directory and train.txt can no longer be found.

Here the relative path is resolved against the yaml's own directory and an
absolute runtime yaml is written next to it, so the dataset location does not
depend on the CWD the run was launched from.
"""
from pathlib import Path

import yaml


def resolve_data_yaml(data_arg):
    """Resolve the dataset `path` to an absolute path and return a yaml usable by ultralytics.

    A relative path is taken relative to the source yaml's directory, matching the
    `path: ../data/yolo` form used in cfg/voc.yaml. The generated runtime yaml is
    named `.<stem>_abs.yaml` and lives in the same directory as the source.
    """
    src = Path(data_arg).resolve()
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))

    root = Path(cfg.get("path", "."))
    if not root.is_absolute():
        root = (src.parent / root).resolve()
    cfg["path"] = str(root)

    out = src.parent / f".{src.stem}_abs.yaml"
    out.write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return str(out)