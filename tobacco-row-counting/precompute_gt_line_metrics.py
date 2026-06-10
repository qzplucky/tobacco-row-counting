# -*- coding: utf-8 -*-
import os
import json
import csv
import argparse
import math
import glob
import tqdm

# Reuse your project config + dataloader wrapper (to keep split consistent)
from utils.utils import load_config
from train_endzonematch import dataset_loader_wrapper  # ensure split matches training


def _polyline_length(points):
    if not points or len(points) < 2:
        return 0.0
    L = 0.0
    for i in range(len(points) - 1):
        x1, y1 = float(points[i][0]), float(points[i][1])
        x2, y2 = float(points[i + 1][0]), float(points[i + 1][1])
        L += math.hypot(x2 - x1, y2 - y1)
    return float(L)


def _labelme_json_to_id(json_path, data):
    # Prefer imagePath stem if available
    imgp = data.get("imagePath", None)
    if isinstance(imgp, str) and imgp.strip():
        return os.path.splitext(os.path.basename(imgp))[0]
    return os.path.splitext(os.path.basename(json_path))[0]


def _build_labelme_map(json_files):
    m = {}
    collisions = {}
    for p in json_files:
        sid = os.path.splitext(os.path.basename(p))[0]
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            sid = _labelme_json_to_id(p, data)
        except Exception:
            sid = os.path.splitext(os.path.basename(p))[0]

        if sid in m:
            collisions.setdefault(sid, []).append(p)
            continue
        m[sid] = p

    if collisions:
        print("[Warn] Labelme JSON id collisions (show first 20):")
        for k, v in list(collisions.items())[:20]:
            print(f"  id={k} -> kept={m[k]} | dropped={v}")
    return m


def _parse_labelme_poly_len(json_path, shape_type="linestrip", label_filter=None):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    shapes = data.get("shapes", [])
    total = 0.0
    for shp in shapes:
        st = str(shp.get("shape_type", "")).lower()
        if st != str(shape_type).lower():
            continue
        if label_filter is not None and shp.get("label", None) != label_filter:
            continue
        pts = shp.get("points", None)
        if not isinstance(pts, list) or len(pts) < 2:
            continue
        total += _polyline_length(pts)
    return float(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\session\ms\rgb.yaml")
    ap.add_argument("--gt_json_dir", type=str, default=r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\labelme_jsons", help="Directory containing Labelme JSON (linestrip) annotations")
    ap.add_argument("--out_json", type=str, default=r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\GTdata\678m_mask15_gtdata2_line_metrics_polyline.json")
    ap.add_argument("--out_csv", type=str, default=r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\GTdata\678m_mask15_gtdata3_line_metrics_polyline.csv")
    ap.add_argument("--data_root", type=str, default=r"dataset\learning")
    ap.add_argument("--savage_mode", type=int, default=0)
    ap.add_argument("--shape_type", type=str, default="linestrip")
    ap.add_argument("--label", type=str, default="", help="Optional label filter; empty means no filtering")
    args = ap.parse_args()

    session_settings = load_config(args.config)

    # Keep val/test split consistent with training
    root = args.data_root
    train_loader, val_loader = dataset_loader_wrapper(root, session_settings, savage_mode=args.savage_mode)

    # Build JSON map
    json_files = []
    json_files.extend(glob.glob(os.path.join(args.gt_json_dir, "**", "*.json"), recursive=True))
    if not json_files:
        raise RuntimeError(f"No json found under: {args.gt_json_dir}")
    json_map = _build_labelme_map(sorted(json_files))

    label_filter = args.label if args.label.strip() else None

    gt_cache = {}

    for batch in tqdm.tqdm(val_loader, desc="Precompute GT polyline length"):
        names = batch["name"]
        if not isinstance(names, (list, tuple)):
            names = [names]

        for name in names:
            name = str(name)
            stem = os.path.splitext(name)[0]

            # try direct match
            json_path = json_map.get(stem, None)
            if json_path is None:
                json_path = json_map.get(name, None)

            if json_path is None:
                raise KeyError(
                    f"[GT JSON miss] name='{name}' (stem='{stem}') not found in gt_json_dir map. "
                    f"Please ensure JSON id matches dataset 'name'."
                )

            gt_len = _parse_labelme_poly_len(
                json_path,
                shape_type=args.shape_type,
                label_filter=label_filter
            )
            gt_cache[stem] = {"gt_line_len": float(gt_len)}

    # Save JSON
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(gt_cache, f, ensure_ascii=False, indent=2)

    # Save CSV
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "gt_line_len"])
        for name, d in gt_cache.items():
            w.writerow([name, d["gt_line_len"]])

    print(f"[OK] Saved: {args.out_json}")
    print(f"[OK] Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
