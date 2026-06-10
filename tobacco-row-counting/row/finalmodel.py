# -*- coding: utf-8 -*-
"""
batch_eval_all_dates_from_csv_output_enhanced.py

说明：
1. 保持原始后处理流程不变：
   二值化 -> skeletonize -> connectedComponents -> 最远端点对 -> Dijkstra -> 固定窗口平滑
2. 在原始代码基础上只增加输出结果：
   - skeleton_raw.png
   - smoothed_polylines_mask.png
   - vis_polylines.png
   - vis_plants.png
3. 将植株点位置改为：从 polyline 起点开始，每隔一个 spacing_px 往后打点
4. 行段数指标、长度指标、计数指标保持原文件逻辑不变
5. 在保持现有保存结果不变的基础上，额外增加：
   - vis_mask_overlay.png          : 网络输出二值掩码覆盖在RGB图上
   - vis_pred_gt_rows.png         : 真实行线(红) + 提取行线(橙)
   - vis_rows_plants.png          : 提取行线(橙) + 植株框(红)
"""

import os
import glob
import csv
import json
import math
import heapq
from typing import Optional, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.morphology import skeletonize

try:
    import rasterio
    HAS_RASTERIO = True
except Exception:
    HAS_RASTERIO = False


# =========================================================
# 1) 用户配置
# =========================================================
PRED_ROOT = r"C:\Users\GIV\Project\winproject\DL_vineyard_segmentation_study-main\DL_vineyard_segmentation_study-main\finalpredictions"

DATE_TO_GT_ROW_JSON_DIR = {
    "2023629": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\labelme_jsons",
    "2023714": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\labelme_jsons",
    "2023823": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\labelme_jsons",
    "2024818": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\labelme_jsons",
    "2025612": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\labelme_jsons",
    "2023802": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\labelme_jsons",
    "2023678": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\labelme_jsons",
    "202350m": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\labelme_jsons",
}

DATE_TO_GT_COUNT_CSV = {
    "2023629": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\count_csv\629plant_count_summary.csv",
    "2023714": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\count_csv\714plant_count_summary.csv",
    "2023823": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\count_csv\823plant_count_summary.csv",
    "2024818": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\count_csv\818100count.csv",
    "2025612": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\count_csv\612count.csv",
    "2023802": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\count_csv\802count.csv",
    "2023678": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\count_csv\678plant_count_summary.csv",
    "202350m": r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\count_csv\678plant_count_summary.csv",
}

GT_COUNT_IMAGE_COL = "image_name"
GT_COUNT_VALUE_COL = "plant_count"

RGB_DIR = r"C:\Users\GIV\Project\winproject\DL_vineyard_segmentation_study-main\DL_vineyard_segmentation_study-main\dataset\learning\data3\altum\imagesall"
OUT_ROOT = r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\batch_eval_results_output_retancleredthin43"

GT_POLY_SHAPE_TYPE = "linestrip"
GT_POLY_LABEL = None
STRICT_GT_ROW_JSON = True
STRICT_GT_COUNT_CSV = True

MASK_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy")

MIN_COMP_PIXELS = 0
SMOOTH_WINDOW = 7
ALLOW_LOOP_COMPONENT = True

DO_PLANT_EXPORT = True
EXPORT_PLANT_POINTS = True
EXPORT_PRED_POLYLINES_JSON = True

REFERENCE_PLANT_SPACING_CM = 62
RGB_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

PLANT_POINT_RADIUS = 6
PLANT_BOX_HALF = 8
POLYLINE_VIS_THICKNESS = 2
SMOOTH_POLYLINE_MASK_THICKNESS = 4

# 额外导出用于论文流程图展示的中间结果
EXPORT_DEBUG_PIPELINE_IMAGES = True
ENDPOINT_RADIUS = 6
SELECTED_PAIR_RADIUS = 8
RAW_PATH_VIS_THICKNESS = 4
SMOOTH_PATH_VIS_THICKNESS = 4
DEBUG_SKELETON_VIS_THICKNESS = 4  # 仅用于 2/3/4 中间结果图的显示线宽，不参与计算

# 可视化颜色（OpenCV 使用 BGR）
ENDPOINT_COLOR = (0, 0, 255)               # 普通端点：红色
SELECTED_ENDPOINT_PAIR_COLOR = (0, 255, 0) # 从端点中选出的点对：绿色
SELECTED_NODE_PAIR_COLOR = (255, 0, 0)     # 从所有节点中选出的点对：蓝色

# ===== 新增：RGB上的额外可视化参数 =====
MASK_OVERLAY_COLOR = (230, 240, 245) # 掩码覆盖颜色：浅绿色，BGR
MASK_OVERLAY_ALPHA = 0.80                    # 掩码透明度

GT_ROW_COLOR = (0, 0, 255)                 # GT真实行线：红色
PRED_ROW_COLOR = (0, 255, 0)             # 提取行线：橙色
ROW_COMPARE_THICKNESS = 2

PLANT_VIS_COLOR = (0, 0, 255)              # 植株框：红色
PLANT_VIS_THICKNESS = 1


# =========================================================
# 2) IO helpers
# =========================================================
def list_files_recursive(root: str, exts) -> List[str]:
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    return sorted(files)


def stem_no_ext(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def normalize_image_id(x: str) -> str:
    s = str(x).strip()
    s = os.path.basename(s)
    s = os.path.splitext(s)[0]
    return s


def load_mask(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".npy":
        arr = np.load(path)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return arr

    if ext in (".tif", ".tiff"):
        if HAS_RASTERIO:
            with rasterio.open(path) as src:
                return src.read(1)
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise RuntimeError(f"Failed to read tif: {path}. Install rasterio or check file.")
        if arr.ndim == 3:
            arr = arr[..., 0]
        return arr

    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def binarize_mask(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    return (a >= 128)


def find_rgb_by_stem(stem: str, rgb_root: Optional[str]):
    if not rgb_root:
        return None
    for ext in RGB_EXTS:
        cand = os.path.join(rgb_root, stem + ext)
        if os.path.exists(cand):
            return cand
    for ext in RGB_EXTS:
        pattern = os.path.join(rgb_root, "**", stem + ext)
        hits = glob.glob(pattern, recursive=True)
        if hits:
            return hits[0]
    return None


def save_binary_image(mask01: np.ndarray, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    arr = (mask01.astype(np.uint8) > 0).astype(np.uint8) * 255
    ok = cv2.imwrite(save_path, arr)
    if not ok:
        raise RuntimeError(f"Failed to save image: {save_path}")


def load_gt_count_map_from_csv(csv_path: str,
                               image_col: str = "image_name",
                               count_col: str = "plant_count") -> Dict[str, int]:
    if not os.path.exists(csv_path):
        raise RuntimeError(f"GT count CSV not found: {csv_path}")

    with open(csv_path, "rb") as f:
        raw_head = f.read(4096)

    encodings_to_try = []
    if raw_head.startswith(b"\xff\xfe") or raw_head.startswith(b"\xfe\xff"):
        encodings_to_try.extend(["utf-16", "utf-16-le", "utf-16-be"])
    elif raw_head.startswith(b"\xef\xbb\xbf"):
        encodings_to_try.extend(["utf-8-sig", "utf-8"])
    else:
        encodings_to_try.extend([
            "utf-8", "utf-8-sig", "gb18030", "gbk", "cp936",
            "utf-16", "utf-16-le", "utf-16-be", "latin1"
        ])

    last_err = None
    df = None
    read_modes = [{"sep": ",", "engine": "python"}, {"sep": None, "engine": "python"}]

    for enc in encodings_to_try:
        for mode in read_modes:
            try:
                df = pd.read_csv(csv_path, encoding=enc, sep=mode["sep"], engine=mode["engine"])
                print(f"[OK] GT count CSV loaded: {csv_path} | encoding={enc} | sep={mode['sep']}")
                break
            except Exception as e:
                last_err = e
                continue
        if df is not None:
            break

    if df is None:
        raise RuntimeError(f"Failed to read GT count CSV: {csv_path}\nLast error: {last_err}")

    df.columns = [str(c).strip() for c in df.columns]
    cols = {c.strip().lower(): c for c in df.columns}
    image_col_l = image_col.strip().lower()
    count_col_l = count_col.strip().lower()

    if image_col_l not in cols:
        raise KeyError(f"{csv_path} missing image column '{image_col}'. Actual columns: {list(df.columns)}")
    if count_col_l not in cols:
        raise KeyError(f"{csv_path} missing count column '{count_col}'. Actual columns: {list(df.columns)}")

    real_image_col = cols[image_col_l]
    real_count_col = cols[count_col_l]

    gt_map: Dict[str, int] = {}
    dup_ids: List[str] = []

    for _, row in df.iterrows():
        sid = normalize_image_id(row[real_image_col])
        if sid == "" or str(row[real_count_col]).strip() == "":
            continue

        try:
            gt_count = int(round(float(row[real_count_col])))
        except Exception:
            raise ValueError(f"Invalid GT count in CSV: image={row[real_image_col]}, value={row[real_count_col]}")

        if sid in gt_map:
            dup_ids.append(sid)
        gt_map[sid] = gt_count

    if dup_ids:
        print("[Warn] Duplicate image ids found in GT count CSV. Later rows overwrite earlier rows. First 20 examples:")
        for x in dup_ids[:20]:
            print(f"  {x}")

    print(f"[OK] Loaded {len(gt_map)} GT count records from CSV.")
    return gt_map


def resolve_gsd_from_image_id(image_id: str) -> float:
    sid = str(image_id).strip()
    if sid.startswith("823_") or sid.startswith("818100_"):
        return 2.69
    return 1.34


# =========================================================
# 3) Labelme JSON helpers
# =========================================================
def _polyline_length(points: List[List[float]]) -> float:
    if not points or len(points) < 2:
        return 0.0
    L = 0.0
    for i in range(len(points) - 1):
        x1, y1 = float(points[i][0]), float(points[i][1])
        x2, y2 = float(points[i + 1][0]), float(points[i + 1][1])
        L += math.hypot(x2 - x1, y2 - y1)
    return float(L)


def labelme_json_to_id(json_path: str, data: dict) -> str:
    imgp = data.get("imagePath", None)
    if isinstance(imgp, str) and imgp.strip():
        return stem_no_ext(os.path.basename(imgp))
    return stem_no_ext(json_path)


def parse_labelme_poly_stats(
    json_path: str,
    shape_type: str = "linestrip",
    label_filter: Optional[str] = None,
) -> Tuple[float, int]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    shapes = data.get("shapes", [])
    total_len = 0.0
    count = 0
    for shp in shapes:
        st = str(shp.get("shape_type", "")).lower()
        if st != str(shape_type).lower():
            continue
        if label_filter is not None and shp.get("label", None) != label_filter:
            continue
        pts = shp.get("points", None)
        if not isinstance(pts, list) or len(pts) < 2:
            continue
        total_len += _polyline_length(pts)
        count += 1
    return float(total_len), int(count)


def load_gt_polylines_from_labelme(
    json_path: str,
    shape_type: str = "linestrip",
    label_filter: Optional[str] = None,
) -> List[List[Tuple[float, float]]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    polylines: List[List[Tuple[float, float]]] = []

    for shp in data.get("shapes", []):
        st = str(shp.get("shape_type", "")).lower()
        if st != str(shape_type).lower():
            continue
        if label_filter is not None and shp.get("label", None) != label_filter:
            continue

        pts = shp.get("points", None)
        if not isinstance(pts, list) or len(pts) < 2:
            continue

        poly = [(float(x), float(y)) for x, y in pts]
        polylines.append(poly)

    return polylines


def build_labelme_map(json_files: List[str]) -> Dict[str, str]:
    m: Dict[str, str] = {}
    collisions: Dict[str, List[str]] = {}
    for p in json_files:
        sid = stem_no_ext(p)
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            sid = labelme_json_to_id(p, data)
        except Exception:
            sid = stem_no_ext(p)

        if sid in m:
            collisions.setdefault(sid, []).append(p)
            continue
        m[sid] = p

    if collisions:
        print("[Warn] Labelme JSON id collisions. Showing first 20:")
        for k, v in list(collisions.items())[:20]:
            print(f"  id={k} -> kept={m[k]} | dropped={v}")
    return m


# =========================================================
# 4) Pred polyline extraction from skeleton
# =========================================================
_NEI8 = [(-1, -1), (0, -1), (1, -1),
         (-1,  0),          (1,  0),
         (-1,  1), (0,  1), (1,  1)]


def _smooth_points_xy(points_xy: List[Tuple[int, int]], win: int) -> List[Tuple[float, float]]:
    if not points_xy or len(points_xy) < 3 or win <= 1:
        return [(float(x), float(y)) for x, y in points_xy]
    win = max(3, win | 1)

    xs = np.array([p[0] for p in points_xy], dtype=np.float32)
    ys = np.array([p[1] for p in points_xy], dtype=np.float32)

    pad = win // 2
    xs_pad = np.pad(xs, (pad, pad), mode="edge")
    ys_pad = np.pad(ys, (pad, pad), mode="edge")
    ker = np.ones(win, dtype=np.float32) / float(win)

    xs2 = np.convolve(xs_pad, ker, mode="valid")
    ys2 = np.convolve(ys_pad, ker, mode="valid")
    return [(float(x), float(y)) for x, y in zip(xs2, ys2)]


def _polyline_length_xy(points_xy: List[Tuple[float, float]]) -> float:
    if not points_xy or len(points_xy) < 2:
        return 0.0
    L = 0.0
    for i in range(len(points_xy) - 1):
        x1, y1 = points_xy[i]
        x2, y2 = points_xy[i + 1]
        L += math.hypot(x2 - x1, y2 - y1)
    return float(L)


def _component_nodes(comp01: np.ndarray) -> List[Tuple[int, int]]:
    ys, xs = np.where(comp01 > 0)
    return list(zip(xs.tolist(), ys.tolist()))


def _build_graph(nodes: List[Tuple[int, int]]) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    s = set(nodes)
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for (x, y) in nodes:
        nbs = []
        for dx, dy in _NEI8:
            xx, yy = x + dx, y + dy
            if (xx, yy) in s:
                nbs.append((xx, yy))
        adj[(x, y)] = nbs
    return adj


def _find_endpoints(adj: Dict[Tuple[int, int], List[Tuple[int, int]]]) -> List[Tuple[int, int]]:
    return [p for p, nbs in adj.items() if len(nbs) == 1]


def _farthest_pair(points: List[Tuple[int, int]]) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    if len(points) < 2:
        return None
    best = (points[0], points[1])
    best_d2 = -1.0
    for i in range(len(points)):
        x1, y1 = points[i]
        for j in range(i + 1, len(points)):
            x2, y2 = points[j]
            d2 = (x1 - x2) ** 2 + (y1 - y2) ** 2
            if d2 > best_d2:
                best_d2 = d2
                best = (points[i], points[j])
    return best


def _edge_weight(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return math.sqrt(2) if (dx == 1 and dy == 1) else 1.0


def _dijkstra_path(adj: Dict[Tuple[int, int], List[Tuple[int, int]]],
                   start: Tuple[int, int],
                   goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    pq = [(0.0, start)]
    dist = {start: 0.0}
    prev: Dict[Tuple[int, int], Tuple[int, int]] = {}
    visited = set()

    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        if u == goal:
            break
        for v in adj.get(u, []):
            nd = d + _edge_weight(u, v)
            if (v not in dist) or (nd < dist[v]):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))

    if goal not in dist:
        return None

    path = [goal]
    cur = goal
    while cur != start:
        cur = prev[cur]
        path.append(cur)
    path.reverse()
    return path


def extract_pred_polylines_from_skeleton(pr_skel: np.ndarray):
    sk_u8 = (pr_skel.astype(np.uint8) > 0).astype(np.uint8) * 255
    num_labels, labels = cv2.connectedComponents(sk_u8, connectivity=8)
    labels = labels.astype(np.int32)

    polylines: List[List[Tuple[int, int]]] = []
    debug_records: List[dict] = []
    graph_list: List[Dict] = []  # 新增：保存所有连通域的图结构

    for lab in range(1, num_labels):
        comp01 = (labels == lab).astype(np.uint8)
        if int(comp01.sum()) < MIN_COMP_PIXELS:
            continue

        nodes = _component_nodes(comp01)
        if len(nodes) < 2:
            continue

        adj = _build_graph(nodes)  # 8邻域无向加权图
        endpoints = _find_endpoints(adj)

        selected_pair = None
        path = None
        pair_type = ""

        if len(endpoints) >= 2:
            pair = _farthest_pair(endpoints)
            if pair is None:
                continue
            s, t = pair
            path = _dijkstra_path(adj, s, t)
            if path is None or len(path) < 2:
                continue
            selected_pair = (s, t)
            pair_type = "endpoint_pair"
        else:
            if not ALLOW_LOOP_COMPONENT:
                continue
            pair = _farthest_pair(nodes)
            if pair is None:
                continue
            s, t = pair
            path = _dijkstra_path(adj, s, t)
            if path is None or len(path) < 2:
                continue
            selected_pair = (s, t)
            pair_type = "node_pair"

        polylines.append(path)
        debug_records.append({
            "label": int(lab),
            "nodes": nodes,
            "endpoints": endpoints,
            "selected_pair": selected_pair,
            "pair_type": pair_type,
            "raw_path": path,
            "adj": adj,  # 新增：保存图结构
        })
        graph_list.append({"label": lab, "adj": adj})  # 新增

    # 增加返回 graph_list
    return polylines, labels, debug_records, graph_list


# =========================================================
# 新增：8邻域无向加权图可视化函数
# =========================================================
def draw_graph_visualization(
        image_shape_hw: Tuple[int, int],
        adj: Dict[Tuple[int, int], List[Tuple[int, int]]],
        thickness: int = 4
) -> np.ndarray:
    """
    可视化8邻域无向加权图
    节点：白色小圆点
    边线按权重区分颜色：
        权重1（上下左右4邻域）→ 蓝色
        权重√2（斜向8邻域）→ 橙色
    不标注任何权值文字
    """
    h, w = image_shape_hw
    vis = np.zeros((h, w, 3), dtype=np.uint8)

    # 颜色定义 (BGR)
    NODE_COLOR = (255, 255, 255)  # 节点：白色
    EDGE_W1_COLOR = (255, 0, 0)  # 权重1：蓝色
    EDGE_SQ2_COLOR = (0, 165, 255)  # 权重√2：橙色

    # 绘制所有节点
    for (x, y) in adj.keys():
        cv2.circle(vis, (x, y), 1, NODE_COLOR, -1, lineType=cv2.LINE_AA)

    # 绘制所有无向边，按权重分色，去重不重复绘制
    drawn_edges = set()
    for (x1, y1), neighbors in adj.items():
        for (x2, y2) in neighbors:
            edge_key = tuple(sorted([(x1, y1), (x2, y2)]))
            if edge_key in drawn_edges:
                continue
            drawn_edges.add(edge_key)

            # 判断边权重
            dx = abs(x1 - x2)
            dy = abs(y1 - y2)
            if dx == 1 and dy == 1:
                # 斜向对角线，权重√2
                line_color = EDGE_SQ2_COLOR
            else:
                # 横竖直边，权重1
                line_color = EDGE_W1_COLOR

            # 只画线，不写任何文字
            cv2.line(vis, (x1, y1), (x2, y2), line_color, thickness, lineType=cv2.LINE_AA)

    return vis
# =========================================================
# 5) Plant point generation along polyline
# =========================================================
def _interp_point_along_polyline(points: List[Tuple[float, float]], cumdist: np.ndarray, d: float) -> Tuple[float, float]:
    if d <= 0.0:
        return points[0]
    if d >= float(cumdist[-1]):
        return points[-1]

    idx = int(np.searchsorted(cumdist, d, side="right")) - 1
    idx = max(0, min(idx, len(points) - 2))

    d0 = float(cumdist[idx])
    d1 = float(cumdist[idx + 1])
    if d1 <= d0 + 1e-12:
        return points[idx]

    t = (d - d0) / (d1 - d0)
    x0, y0 = points[idx]
    x1, y1 = points[idx + 1]
    return (x0 + t * (x1 - x0), y0 + t * (y1 - y0))


def polyline_to_plant_points(poly_xy: List[Tuple[float, float]], spacing_px: float) -> Tuple[int, List[Tuple[float, float]], float]:
    if not poly_xy or len(poly_xy) < 2:
        return 0, [], 0.0

    cum = [0.0]
    for i in range(len(poly_xy) - 1):
        x0, y0 = poly_xy[i]
        x1, y1 = poly_xy[i + 1]
        cum.append(cum[-1] + math.hypot(x1 - x0, y1 - y0))
    cumdist = np.array(cum, dtype=np.float32)
    total_len = float(cumdist[-1])

    if total_len <= 1e-9 or spacing_px <= 1e-9:
        return 0, [], total_len

    plant_cnt = int(math.floor(total_len / spacing_px) + 1)
    if plant_cnt < 1:
        plant_cnt = 1

    pts: List[Tuple[float, float]] = []
    for k in range(plant_cnt):
        d = float(k) * float(spacing_px)
        if d > total_len:
            d = total_len
        pts.append(_interp_point_along_polyline(poly_xy, cumdist, d))

    return plant_cnt, pts, total_len


def summarize_pred_plants(pred_polylines: List[List[Tuple[float, float]]], image_id: str):
    if REFERENCE_PLANT_SPACING_CM <= 0:
        raise ValueError("Invalid REFERENCE_PLANT_SPACING_CM. It must be > 0.")

    gsd_cm_per_px = resolve_gsd_from_image_id(image_id)
    if gsd_cm_per_px <= 0:
        raise ValueError("Invalid gsd_cm_per_px. It must be > 0.")

    spacing_px = float(REFERENCE_PLANT_SPACING_CM) / float(gsd_cm_per_px)
    if spacing_px <= 0:
        raise ValueError("Invalid spacing_px after conversion.")

    rows = []
    plants_dict: Dict[int, List[Tuple[float, float]]] = {}
    polylines_dict: Dict[int, List[Tuple[float, float]]] = {}
    total_plants = 0

    for i, poly in enumerate(pred_polylines):
        poly_len = _polyline_length_xy(poly)
        if poly_len <= 1e-9:
            plant_cnt = 0
            plant_pts = []
        else:
            plant_cnt, plant_pts, poly_len = polyline_to_plant_points(poly, spacing_px=spacing_px)

        rows.append([
            i,
            round(poly_len, 4),
            round(spacing_px, 4),
            round(float(REFERENCE_PLANT_SPACING_CM), 4),
            round(float(gsd_cm_per_px), 6),
            int(plant_cnt),
        ])
        plants_dict[i] = plant_pts
        polylines_dict[i] = poly
        total_plants += int(plant_cnt)

    return {
        "gsd_cm_per_px": float(gsd_cm_per_px),
        "spacing_px": spacing_px,
        "rows": rows,
        "plants_dict": plants_dict,
        "polylines_dict": polylines_dict,
        "pred_total_plants": int(total_plants),
    }


# =========================================================
# 6) Visualization / export helpers
# =========================================================
def _make_color_map(n, seed=123):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=3, dtype=np.uint8) for _ in range(n)]


def _get_background_canvas(rgb_path: Optional[str], image_shape_hw: Tuple[int, int]) -> np.ndarray:
    if rgb_path is not None and os.path.exists(rgb_path):
        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        if rgb is not None:
            return rgb
    h, w = image_shape_hw
    return np.zeros((h, w, 3), dtype=np.uint8)


def render_polylines_mask(image_shape_hw: Tuple[int, int],
                          polylines_xy: List[List[Tuple[float, float]]],
                          thickness: int = 1) -> np.ndarray:
    h, w = image_shape_hw
    canvas = np.zeros((h, w), dtype=np.uint8)
    for poly in polylines_xy:
        pts = np.array([[int(round(x)), int(round(y))] for x, y in poly], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(canvas, [pts], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_8)
    return canvas > 0


def thicken_binary_mask(mask01: np.ndarray, thickness: int = 2) -> np.ndarray:
    """
    仅用于可视化显示，将二值骨架线加粗。
    不改变原始骨架，不参与端点识别、路径恢复、平滑和行长/株数计算。
    """
    mask_u8 = (mask01.astype(np.uint8) > 0).astype(np.uint8) * 255
    if thickness <= 1:
        return mask_u8

    kernel = np.ones((thickness, thickness), np.uint8)
    thick = cv2.dilate(mask_u8, kernel, iterations=1)
    return thick


def draw_polylines_only(bg: np.ndarray,
                        polylines_xy: List[List[Tuple[float, float]]]) -> np.ndarray:
    out = bg.copy()
    col = (0, 0, 255)   # 红色，BGR

    for poly in polylines_xy:
        pts = np.array([[int(round(x)), int(round(y))] for x, y in poly], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(
                out,
                [pts],
                isClosed=False,
                color=col,
                thickness=POLYLINE_VIS_THICKNESS,
                lineType=cv2.LINE_8
            )
    return out


# def draw_plants_only(bg: np.ndarray,
#                      plants_xy: List[List[Tuple[float, float]]]) -> np.ndarray:
#     out = bg.copy()
#     col = (0, 0, 255)   # 红色
#
#     for pts in plants_xy:
#         for (x, y) in pts:
#             cx = int(round(x))
#             cy = int(round(y))
#
#             x1 = cx - PLANT_BOX_HALF
#             y1 = cy - PLANT_BOX_HALF
#             x2 = cx + PLANT_BOX_HALF
#             y2 = cy + PLANT_BOX_HALF
#
#             cv2.rectangle(out, (x1, y1), (x2, y2), col, 1, lineType=cv2.LINE_AA)
#
#     return out

def draw_plants_only(bg: np.ndarray,
                     plants_xy: List[List[Tuple[float, float]]]) -> np.ndarray:
    out = bg.copy()
    col = (0, 0, 255)   # 红色
    for pts in plants_xy:
        for (x, y) in pts:
            cv2.circle(out, (int(round(x)), int(round(y))), PLANT_POINT_RADIUS, col, -1, lineType=cv2.LINE_AA)
    return out

# ===== 新增：RGB上的额外可视化函数 =====
def draw_mask_overlay_on_rgb(bg: np.ndarray,
                             mask01: np.ndarray,
                             color=(200, 255, 200),
                             alpha: float = 0.35) -> np.ndarray:
    out = bg.copy()
    mask_idx = (mask01 > 0)

    overlay = np.zeros_like(out, dtype=np.uint8)
    overlay[mask_idx] = color

    # 只在mask区域融合，背景保持原图不变
    out[mask_idx] = cv2.addWeighted(
        out[mask_idx], 1 - alpha,
        overlay[mask_idx], alpha,
        0
    )
    return out


def draw_polylines_with_color(bg: np.ndarray,
                              polylines_xy: List[List[Tuple[float, float]]],
                              color=(0, 0, 255),
                              thickness: int = 3) -> np.ndarray:
    out = bg.copy()
    for poly in polylines_xy:
        pts = np.array([[int(round(x)), int(round(y))] for x, y in poly], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(
                out,
                [pts],
                isClosed=False,
                color=color,
                thickness=thickness,
                lineType=cv2.LINE_AA
            )
    return out


def draw_pred_gt_rows_on_rgb(bg: np.ndarray,
                             gt_polylines_xy: List[List[Tuple[float, float]]],
                             pred_polylines_xy: List[List[Tuple[float, float]]]) -> np.ndarray:
    out = bg.copy()

    # 先画GT真实行线（红色）
    out = draw_polylines_with_color(
        out,
        gt_polylines_xy,
        color=GT_ROW_COLOR,
        thickness=ROW_COMPARE_THICKNESS
    )

    # 再画预测提取行线（橙色）
    out = draw_polylines_with_color(
        out,
        pred_polylines_xy,
        color=PRED_ROW_COLOR,
        thickness=ROW_COMPARE_THICKNESS
    )
    return out


def draw_rows_and_plants_on_rgb(bg: np.ndarray,
                                pred_polylines_xy: List[List[Tuple[float, float]]],
                                plants_xy: List[List[Tuple[float, float]]]) -> np.ndarray:
    out = bg.copy()

    # 先画提取行线（橙色）
    for poly in pred_polylines_xy:
        pts = np.array([[int(round(x)), int(round(y))] for x, y in poly], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(
                out,
                [pts],
                isClosed=False,
                color=PRED_ROW_COLOR,
                thickness=ROW_COMPARE_THICKNESS,
                lineType=cv2.LINE_AA
            )

    # 再画植株框（红色）
    for pts in plants_xy:
        for (x, y) in pts:
            cx = int(round(x))
            cy = int(round(y))

            x1 = cx - PLANT_BOX_HALF
            y1 = cy - PLANT_BOX_HALF
            x2 = cx + PLANT_BOX_HALF
            y2 = cy + PLANT_BOX_HALF

            cv2.rectangle(
                out,
                (x1, y1), (x2, y2),
                PLANT_VIS_COLOR,
                PLANT_VIS_THICKNESS,
                lineType=cv2.LINE_AA
            )

    return out


def render_component_labels(labels: np.ndarray,
                            thickness: int = 1) -> np.ndarray:
    """
    将不同骨架连通域渲染为固定亮色。
    thickness 只控制保存图像中的显示线宽，不改变 labels 或后续计算。
    """
    h, w = labels.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    max_lab = int(labels.max())
    if max_lab <= 0:
        return out

    bright_colors = [
        (0, 255, 255),    # 黄
        (0, 255, 0),      # 绿
        (255, 255, 0),    # 青
        (255, 0, 255),    # 品红
        (0, 165, 255),    # 橙
        (255, 0, 0),      # 蓝
        (203, 192, 255),  # 粉
        (0, 255, 127),    # 春绿
        (255, 255, 255),  # 白
        (147, 20, 255),   # 深粉紫
        (255, 191, 0),    # 天蓝偏亮
        (50, 255, 255),   # 亮黄
    ]

    if thickness <= 1:
        for lab in range(1, max_lab + 1):
            color = bright_colors[(lab - 1) % len(bright_colors)]
            out[labels == lab] = color
    else:
        kernel = np.ones((thickness, thickness), np.uint8)
        for lab in range(1, max_lab + 1):
            color = bright_colors[(lab - 1) % len(bright_colors)]
            comp = (labels == lab).astype(np.uint8) * 255
            comp_thick = cv2.dilate(comp, kernel, iterations=1)
            out[comp_thick > 0] = color

    return out


def draw_endpoints_on_skeleton(pr_skel: np.ndarray, debug_records: List[dict]) -> np.ndarray:
    out = np.zeros((pr_skel.shape[0], pr_skel.shape[1], 3), dtype=np.uint8)

    skel_vis = thicken_binary_mask(pr_skel, thickness=DEBUG_SKELETON_VIS_THICKNESS)
    out[skel_vis > 0] = (255, 255, 255)

    for rec in debug_records:
        for (x, y) in rec.get("endpoints", []):
            cv2.circle(out, (int(round(x)), int(round(y))), ENDPOINT_RADIUS,
                       ENDPOINT_COLOR, -1, lineType=cv2.LINE_AA)

        pair = rec.get("selected_pair", None)
        pair_type = rec.get("pair_type", "")
        if pair is not None:
            if pair_type == "endpoint_pair":
                pair_color = SELECTED_ENDPOINT_PAIR_COLOR
            elif pair_type == "node_pair":
                pair_color = SELECTED_NODE_PAIR_COLOR
            else:
                pair_color = ENDPOINT_COLOR

            s, t = pair
            cv2.circle(out, (int(round(s[0])), int(round(s[1]))), SELECTED_PAIR_RADIUS,
                       pair_color, -1, lineType=cv2.LINE_AA)
            cv2.circle(out, (int(round(t[0])), int(round(t[1]))), SELECTED_PAIR_RADIUS,
                       pair_color, -1, lineType=cv2.LINE_AA)
    return out


def draw_paths_on_black(image_shape_hw: Tuple[int, int],
                        polylines_xy: List[List[Tuple[float, float]]],
                        debug_records: List[dict],
                        thickness: int = 2) -> np.ndarray:
    out = np.zeros((image_shape_hw[0], image_shape_hw[1], 3), dtype=np.uint8)
    line_color = (255, 255, 255)

    for poly in polylines_xy:
        pts = np.array([[int(round(x)), int(round(y))] for x, y in poly], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(
                out,
                [pts],
                isClosed=False,
                color=line_color,
                thickness=thickness,
                lineType=cv2.LINE_8
            )

    for rec in debug_records:
        pair = rec.get("selected_pair", None)
        pair_type = rec.get("pair_type", "")

        if pair is not None:
            if pair_type == "endpoint_pair":
                pair_color = SELECTED_ENDPOINT_PAIR_COLOR
            elif pair_type == "node_pair":
                pair_color = SELECTED_NODE_PAIR_COLOR
            else:
                pair_color = ENDPOINT_COLOR

            s, t = pair
            cv2.circle(
                out,
                (int(round(s[0])), int(round(s[1]))),
                SELECTED_PAIR_RADIUS,
                pair_color,
                -1,
                lineType=cv2.LINE_AA
            )
            cv2.circle(
                out,
                (int(round(t[0])), int(round(t[1]))),
                SELECTED_PAIR_RADIUS,
                pair_color,
                -1,
                lineType=cv2.LINE_AA
            )

    return out


def export_debug_pipeline_images(out_dir: str,
                                 pred_bin: np.ndarray,
                                 pr_skel: np.ndarray,
                                 comp_labels: np.ndarray,
                                 debug_records: List[dict],
                                 pred_polylines_raw: List[List[Tuple[int, int]]],
                                 pred_polylines_smooth: List[List[Tuple[float, float]]],
                                 rgb_path: Optional[str]):
    if not EXPORT_DEBUG_PIPELINE_IMAGES:
        return {}

    os.makedirs(out_dir, exist_ok=True)

    pred_binary_path = os.path.join(out_dir, "1pred_binary.png")
    save_binary_image(pred_bin, pred_binary_path)

    skeleton_raw_path = os.path.join(out_dir, "2skeleton_raw.png")
    skel_vis = thicken_binary_mask(pr_skel, thickness=DEBUG_SKELETON_VIS_THICKNESS)
    cv2.imwrite(skeleton_raw_path, skel_vis)

    skeleton_components_path = os.path.join(out_dir, "3skeleton_components.png")
    comp_vis = render_component_labels(comp_labels, thickness=DEBUG_SKELETON_VIS_THICKNESS)
    cv2.imwrite(skeleton_components_path, comp_vis)

    endpoints_pairs_path = os.path.join(out_dir, "4endpoints_selected_pairs.png")
    endpoints_pairs_vis = draw_endpoints_on_skeleton(pr_skel, debug_records)
    cv2.imwrite(endpoints_pairs_path, endpoints_pairs_vis)

    raw_main_paths_path = os.path.join(out_dir, "5raw_main_paths.png")
    raw_main_paths_vis = draw_paths_on_black(pred_bin.shape, pred_polylines_raw, debug_records, thickness=RAW_PATH_VIS_THICKNESS)
    cv2.imwrite(raw_main_paths_path, raw_main_paths_vis)

    smooth_main_paths_path = os.path.join(out_dir, "6smooth_main_paths.png")
    smooth_main_paths_vis = draw_paths_on_black(pred_bin.shape, pred_polylines_smooth, debug_records, thickness=SMOOTH_PATH_VIS_THICKNESS)
    cv2.imwrite(smooth_main_paths_path, smooth_main_paths_vis)

    return {
        "1pred_binary_png": pred_binary_path,
        "2skeleton_raw_png": skeleton_raw_path,
        "3skeleton_components_png": skeleton_components_path,
        "4endpoints_selected_pairs_png": endpoints_pairs_path,
        "5raw_main_paths_png": raw_main_paths_path,
        "6smooth_main_paths_png": smooth_main_paths_path,
        "debug_components_json": "",
        "debug_dir": out_dir,
    }


def export_pred_rows_csv(rows, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "pred_rows.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "row_id",
            "poly_length_px",
            "spacing_px",
            "reference_spacing_cm",
            "gsd_cm_per_px",
            "plant_count",
        ])
        for r in rows:
            w.writerow(r)
    return path


def export_pred_plants_csv(plants, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "pred_plants.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "plant_idx", "x", "y"])
        for row_id, pts in plants.items():
            for j, (x, y) in enumerate(pts):
                w.writerow([row_id, j, round(float(x), 4), round(float(y), 4)])
    return path


def export_pred_polylines_json(polylines: Dict[int, List[Tuple[float, float]]], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "pred_polylines.json")
    data = {
        "polylines": [
            {"row_id": int(rid), "points": [[float(x), float(y)] for (x, y) in pts]}
            for rid, pts in polylines.items()
        ]
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def plant_export_one(image_id: str,
                     pred_bin: np.ndarray,
                     pred_polylines_raw: List[List[Tuple[int, int]]],
                     pred_polylines_smooth: List[List[Tuple[float, float]]],
                     gt_polylines: List[List[Tuple[float, float]]],
                     pr_skel: np.ndarray,
                     comp_labels: np.ndarray,
                     debug_records: List[dict],
                     image_shape_hw: Tuple[int, int],
                     rgb_path: Optional[str],
                     plant_out_root: str,
                     graph_list: List[dict]  # 新增：接收图结构数据
                     ) -> dict:
    out_dir = os.path.join(plant_out_root, f"run_{image_id}")
    os.makedirs(out_dir, exist_ok=True)

    summary = summarize_pred_plants(pred_polylines_smooth, image_id=image_id)
    rows = summary["rows"]
    plants_dict = summary["plants_dict"]
    polylines_dict = summary["polylines_dict"]
    total_plants = summary["pred_total_plants"]

    rows_csv = export_pred_rows_csv(rows, out_dir)
    plants_csv = ""
    if EXPORT_PLANT_POINTS:
        plants_csv = export_pred_plants_csv(plants_dict, out_dir)

    poly_json = ""
    if EXPORT_PRED_POLYLINES_JSON:
        poly_json = export_pred_polylines_json(polylines_dict, out_dir)

    bg = _get_background_canvas(rgb_path, image_shape_hw)
    plants_list = [plants_dict[i] for i in range(len(pred_polylines_smooth))]

    # 保留原有输出
    vis_polylines = draw_polylines_only(bg, pred_polylines_smooth)
    vis_polylines_path = os.path.join(out_dir, "vis_polylines.png")
    cv2.imwrite(vis_polylines_path, vis_polylines)

    vis_plants = draw_plants_only(bg, plants_list)
    vis_plants_path = os.path.join(out_dir, "vis_plants.png")
    cv2.imwrite(vis_plants_path, vis_plants)

    # ===== 新增1：二值掩码覆盖到RGB图 =====
    vis_mask_overlay = draw_mask_overlay_on_rgb(
        bg,
        pred_bin,
        color=MASK_OVERLAY_COLOR,
        alpha=MASK_OVERLAY_ALPHA
    )
    vis_mask_overlay_path = os.path.join(out_dir, "vis_mask_overlay.png")
    cv2.imwrite(vis_mask_overlay_path, vis_mask_overlay)

    # ===== 新增2：GT真实行线 + 提取行线 =====
    vis_pred_gt_rows = draw_pred_gt_rows_on_rgb(
        bg,
        gt_polylines_xy=gt_polylines,
        pred_polylines_xy=pred_polylines_smooth
    )
    vis_pred_gt_rows_path = os.path.join(out_dir, "vis_pred_gt_rows.png")
    cv2.imwrite(vis_pred_gt_rows_path, vis_pred_gt_rows)

    # ===== 新增3：提取行线 + 植株点 =====
    vis_rows_plants = draw_rows_and_plants_on_rgb(
        bg,
        pred_polylines_xy=pred_polylines_smooth,
        plants_xy=plants_list
    )
    vis_rows_plants_path = os.path.join(out_dir, "vis_rows_plants.png")
    cv2.imwrite(vis_rows_plants_path, vis_rows_plants)

    debug_info = export_debug_pipeline_images(
        out_dir=out_dir,
        pred_bin=pred_bin,
        pr_skel=pr_skel,
        comp_labels=comp_labels,
        debug_records=debug_records,
        pred_polylines_raw=pred_polylines_raw,
        pred_polylines_smooth=pred_polylines_smooth,
        rgb_path=rgb_path,
    )

    # ===================== 新增：保存8邻域图可视化 =====================
    full_adj = {}
    for g in graph_list:
        full_adj.update(g["adj"])

    if full_adj:
        graph_vis = draw_graph_visualization(pred_bin.shape, full_adj, thickness=1)
        graph_vis_path = os.path.join(out_dir, "graph_visualization.png")
        cv2.imwrite(graph_vis_path, graph_vis)
    else:
        graph_vis_path = ""
    # ================================================================


    return {
        "gsd_cm_per_px": summary["gsd_cm_per_px"],
        "spacing_px": summary["spacing_px"],
        "pred_total_plants": total_plants,
        "pred_rows_csv": rows_csv,
        "pred_plants_csv": plants_csv,
        "pred_polylines_json": poly_json,
        "skeleton_raw_png": debug_info.get("2skeleton_raw_png", ""),
        "smoothed_polylines_mask_png": "",
        "vis_polylines": vis_polylines_path,
        "vis_plants": vis_plants_path,

        # 新增
        "vis_mask_overlay": vis_mask_overlay_path,
        "vis_pred_gt_rows": vis_pred_gt_rows_path,
        "vis_rows_plants": vis_rows_plants_path,

        "pred_binary_png": debug_info.get("1pred_binary_png", ""),
        "skeleton_components_png": debug_info.get("3skeleton_components_png", ""),
        "endpoints_selected_pairs_png": debug_info.get("4endpoints_selected_pairs_png", ""),
        "raw_main_paths_png": debug_info.get("5raw_main_paths_png", ""),
        "smooth_main_paths_png": debug_info.get("6smooth_main_paths_png", ""),
        "debug_components_json": debug_info.get("debug_components_json", ""),
        "debug_dir": debug_info.get("debug_dir", ""),
        "out_dir": out_dir,

    }


# =========================================================
# 7) Evaluation per image
# =========================================================
def eval_one(pred_bin: np.ndarray, gt_len_px: float, gt_segments: int) -> dict:
    pr_skel = skeletonize(pred_bin)
    # 接收新增的 graph_list
    pred_polylines_int, comp_labels, debug_records, graph_list = extract_pred_polylines_from_skeleton(pr_skel)

    pred_polylines_smooth: List[List[Tuple[float, float]]] = []
    pred_lens: List[float] = []
    for i, poly in enumerate(pred_polylines_int):
        poly_sm = _smooth_points_xy(poly, SMOOTH_WINDOW)
        pred_polylines_smooth.append(poly_sm)
        pred_lens.append(_polyline_length_xy(poly_sm))
        debug_records[i]["smoothed_path"] = poly_sm

    pred_len_px = float(sum(pred_lens))
    pred_segments = int(len(pred_polylines_smooth))

    len_err = pred_len_px - float(gt_len_px)
    abs_len_err = abs(len_err)
    sq_len_err = float(len_err ** 2)

    if gt_len_px > 1e-9:
        rel_len_err = abs_len_err / float(gt_len_px)
        acc_len = 1.0 - rel_len_err
    else:
        rel_len_err = 0.0 if pred_len_px == 0.0 else 1.0
        acc_len = 1.0 if pred_len_px == 0.0 else 0.0

    seg_err = pred_segments - int(gt_segments)
    abs_seg_err = abs(seg_err)
    sq_seg_err = float(seg_err ** 2)

    if gt_segments > 0:
        rel_seg_err = abs_seg_err / float(gt_segments)
        acc_seg = 1.0 - rel_seg_err
    else:
        rel_seg_err = 0.0 if pred_segments == 0 else 1.0
        acc_seg = 1.0 if pred_segments == 0 else 0.0

    seg_exact_match = int(pred_segments == int(gt_segments))

    return {
        "gt_len_px": float(gt_len_px),
        "pred_len_px": pred_len_px,
        "len_err_px(pred-gt)": len_err,
        "abs_len_err_px": abs_len_err,
        "sq_len_err_px2": sq_len_err,
        "rel_len_err": rel_len_err,
        "acc_len": acc_len,

        "gt_segments": int(gt_segments),
        "pred_segments": pred_segments,
        "seg_err(pred-gt)": seg_err,
        "abs_seg_err": abs_seg_err,
        "sq_seg_err": sq_seg_err,
        "rel_seg_err": rel_seg_err,
        "acc_seg": acc_seg,
        "seg_exact_match": seg_exact_match,

        "_pred_polylines_raw": pred_polylines_int,
        "_pred_polylines": pred_polylines_smooth,
        "_pr_skel": pr_skel,
        "_comp_labels": comp_labels,
        "_debug_records": debug_records,
        "_graph_list": graph_list,  # 新增：返回图结构
    }

# =========================================================
# 8) Metric helpers
# =========================================================
def safe_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    y_mean = float(np.mean(y_true))
    ss_tot = float(np.sum((y_true - y_mean) ** 2))

    if ss_tot <= 1e-12:
        return 1.0 if ss_res <= 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


def round_float_columns(df: pd.DataFrame, ndigits: int = 4) -> pd.DataFrame:
    out = df.copy()
    float_cols = out.select_dtypes(include=["float", "float32", "float64"]).columns
    out[float_cols] = out[float_cols].round(ndigits)
    return out


def build_map(files: List[str]) -> Dict[str, str]:
    m: Dict[str, str] = {}
    collisions: Dict[str, List[str]] = {}
    for p in files:
        k = stem_no_ext(p)
        if k in m:
            collisions.setdefault(k, []).append(p)
            continue
        m[k] = p

    if collisions:
        print("[Warn] Pred mask stem collisions. Showing first 20:")
        for k, v in list(collisions.items())[:20]:
            print(f"  stem={k} -> kept={m[k]} | dropped={v}")
    return m


def infer_model_name(folder_name: str) -> str:
    s = folder_name.lower()
    if "deeplab" in s:
        return "deeplabv3plus"
    if "modsegnet" in s:
        return "modsegnet"
    if "segnet" in s and "modsegnet" not in s:
        return "segnet"
    if "unet" in s:
        return "unet"
    return folder_name


def bounded_acc_micro(pred_total: float, gt_total: float) -> float:
    if gt_total <= 0:
        return 1.0 if pred_total <= 0 else 0.0
    return max(0.0, 1.0 - abs(pred_total - gt_total) / gt_total)


# =========================================================
# 9) 单个模型目录评估
# =========================================================
def evaluate_one_run(
    pred_mask_dir: str,
    gt_row_json_dir: str,
    gt_count_csv: str,
    out_per_image_csv: str,
    out_summary_csv: str,
    plant_out_root: str,
    rgb_dir: Optional[str],
    date_folder: str,
    model_name: str,
    model_run_name: str,
) -> pd.DataFrame:
    pred_files = list_files_recursive(pred_mask_dir, MASK_EXTS)
    if not pred_files:
        raise RuntimeError(f"No pred masks found under: {pred_mask_dir}")
    pr_map = build_map(pred_files)

    row_json_files = list_files_recursive(gt_row_json_dir, (".json",))
    if not row_json_files:
        raise RuntimeError(f"No row Labelme JSON found under: {gt_row_json_dir}")
    row_json_map = build_labelme_map(row_json_files)

    gt_count_map = load_gt_count_map_from_csv(
        gt_count_csv,
        image_col=GT_COUNT_IMAGE_COL,
        count_col=GT_COUNT_VALUE_COL,
    )
    if not gt_count_map:
        raise RuntimeError(f"No valid GT count records found in CSV: {gt_count_csv}")

    common_ids = sorted(set(pr_map.keys()) & set(row_json_map.keys()))
    if not common_ids:
        raise RuntimeError(
            "No common ids between Pred mask stems and row Labelme JSON ids.\n"
            f"Pred sample stems: {list(pr_map.keys())[:20]}\n"
            f"Row JSON sample ids: {list(row_json_map.keys())[:20]}\n"
            "Fix naming / imagePath in json / directory paths.\n"
        )

    if DO_PLANT_EXPORT:
        os.makedirs(plant_out_root, exist_ok=True)

    records = []
    count_missing_gt = 0
    count_fail = 0

    for sid in common_ids:
        pr_path = pr_map[sid]
        gt_row_json_path = row_json_map.get(sid, None)
        if gt_row_json_path is None:
            msg = f"[ERR] Missing row Labelme JSON for id={sid}."
            if STRICT_GT_ROW_JSON:
                raise RuntimeError(msg)
            print("[Warn]", msg, "Skip.")
            continue

        try:
            gt_len_px, gt_segments = parse_labelme_poly_stats(
                gt_row_json_path,
                shape_type=GT_POLY_SHAPE_TYPE,
                label_filter=GT_POLY_LABEL,
            )

            gt_polylines = load_gt_polylines_from_labelme(
                gt_row_json_path,
                shape_type=GT_POLY_SHAPE_TYPE,
                label_filter=GT_POLY_LABEL,
            )
        except Exception as e:
            msg = f"[ERR] Failed to parse row json={gt_row_json_path}: {e}"
            if STRICT_GT_ROW_JSON:
                raise RuntimeError(msg)
            print("[Warn]", msg, "Skip.")
            continue

        pred_arr = load_mask(pr_path)
        pred_bin = binarize_mask(pred_arr)
        r = eval_one(pred_bin, gt_len_px=gt_len_px, gt_segments=gt_segments)

        rgb_path = find_rgb_by_stem(sid, rgb_dir) if rgb_dir else None

        if DO_PLANT_EXPORT:
            plant_info = plant_export_one(
                image_id=sid,
                pred_bin=pred_bin,
                pred_polylines_raw=r["_pred_polylines_raw"],
                pred_polylines_smooth=r["_pred_polylines"],
                gt_polylines=gt_polylines,
                pr_skel=r["_pr_skel"],
                comp_labels=r["_comp_labels"],
                debug_records=r["_debug_records"],
                image_shape_hw=pred_bin.shape,
                rgb_path=rgb_path,
                plant_out_root=plant_out_root,
                graph_list=r["_graph_list"]  # 新增：把图结构传进去
            )
            pred_total_plants = int(plant_info["pred_total_plants"])
            gsd_cm_per_px = float(plant_info["gsd_cm_per_px"])
            spacing_px = float(plant_info["spacing_px"])

            # ========== 单位转换：像素 → 米 ==========
            factor_m_per_px = gsd_cm_per_px / 100.0
            gt_len_m = r["gt_len_px"] * factor_m_per_px
            pred_len_m = r["pred_len_px"] * factor_m_per_px
            len_err_m = pred_len_m - gt_len_m
            abs_len_err_m = abs(len_err_m)
            sq_len_err_m2 = len_err_m ** 2
            if gt_len_m > 1e-9:
                rel_len_err = abs_len_err_m / gt_len_m
                acc_len = 1.0 - rel_len_err
            else:
                rel_len_err = 0.0 if pred_len_m == 0.0 else 1.0
                acc_len = 1.0 if pred_len_m == 0.0 else 0.0

            r.update({
                "gt_len_m": gt_len_m,
                "pred_len_m": pred_len_m,
                "len_err_m(pred-gt)": len_err_m,
                "abs_len_err_m": abs_len_err_m,
                "sq_len_err_m2": sq_len_err_m2,
                "rel_len_err": rel_len_err,
                "acc_len": acc_len,
                "pred_total_plants": pred_total_plants,
                "gsd_cm_per_px": gsd_cm_per_px,
                "spacing_px": spacing_px,
                "pred_rows_csv": plant_info["pred_rows_csv"],
                "pred_plants_csv": plant_info["pred_plants_csv"],
                "pred_polylines_json": plant_info["pred_polylines_json"],
                "skeleton_raw_png": plant_info["skeleton_raw_png"],
                "smoothed_polylines_mask_png": plant_info["smoothed_polylines_mask_png"],
                "vis_polylines": plant_info["vis_polylines"],
                "vis_plants": plant_info["vis_plants"],

                # 新增
                "vis_mask_overlay": plant_info["vis_mask_overlay"],
                "vis_pred_gt_rows": plant_info["vis_pred_gt_rows"],
                "vis_rows_plants": plant_info["vis_rows_plants"],

                "pred_binary_png": plant_info["pred_binary_png"],
                "skeleton_components_png": plant_info["skeleton_components_png"],
                "endpoints_selected_pairs_png": plant_info["endpoints_selected_pairs_png"],
                "raw_main_paths_png": plant_info["raw_main_paths_png"],
                "smooth_main_paths_png": plant_info["smooth_main_paths_png"],
                "debug_components_json": plant_info["debug_components_json"],
                "debug_dir": plant_info["debug_dir"],
                "rgb_path": rgb_path if rgb_path else "",
            })
        else:
            count_summary = summarize_pred_plants(r["_pred_polylines"], image_id=sid)
            pred_total_plants = int(count_summary["pred_total_plants"])
            gsd_cm_per_px = float(count_summary["gsd_cm_per_px"])
            spacing_px = float(count_summary["spacing_px"])
            r.update({
                "pred_total_plants": pred_total_plants,
                "gsd_cm_per_px": gsd_cm_per_px,
                "spacing_px": spacing_px,
                "pred_rows_csv": "",
                "pred_plants_csv": "",
                "pred_polylines_json": "",
                "skeleton_raw_png": "",
                "smoothed_polylines_mask_png": "",
                "vis_polylines": "",
                "vis_plants": "",

                # 新增
                "vis_mask_overlay": "",
                "vis_pred_gt_rows": "",
                "vis_rows_plants": "",

                "pred_binary_png": "",
                "skeleton_components_png": "",
                "endpoints_selected_pairs_png": "",
                "raw_main_paths_png": "",
                "smooth_main_paths_png": "",
                "debug_components_json": "",
                "debug_dir": "",
                "rgb_path": rgb_path if rgb_path else "",
            })

            # 删除旧的像素单位字段
            for old_key in ["gt_len_px", "pred_len_px", "len_err_px(pred-gt)", "abs_len_err_px", "sq_len_err_px2"]:
                if old_key in r:
                    del r[old_key]

        gt_total = gt_count_map.get(sid, None)
        if gt_total is None:
            count_missing_gt += 1
            msg = f"[ERR] Missing GT count in CSV for id={sid}."
            if STRICT_GT_COUNT_CSV:
                raise RuntimeError(msg)
            gt_total = np.nan
            count_err = np.nan
            count_abs_err = np.nan
            count_sq_err = np.nan
            rel_count_err = np.nan
            acc_count_micro = np.nan
        else:
            try:
                gt_total = int(gt_total)
                count_err = int(pred_total_plants - gt_total)
                count_abs_err = abs(count_err)
                count_sq_err = float(count_err ** 2)
                rel_count_err = float(count_abs_err / gt_total) if gt_total > 0 else (0.0 if pred_total_plants == 0 else 1.0)
                acc_count_micro = bounded_acc_micro(pred_total_plants, gt_total)
            except Exception as e:
                count_fail += 1
                msg = f"[ERR] Failed to use GT count from CSV for id={sid}: {e}"
                if STRICT_GT_COUNT_CSV:
                    raise RuntimeError(msg)
                gt_total = np.nan
                count_err = np.nan
                count_abs_err = np.nan
                count_sq_err = np.nan
                rel_count_err = np.nan
                acc_count_micro = np.nan

        r.update({
            "date_folder": date_folder,
            "model_name": model_name,
            "model_run_name": model_run_name,
            "image_id": sid,
            "gt_row_json": gt_row_json_path,
            "gt_count_csv": gt_count_csv,
            "pred_path": pr_path,
            "reference_spacing_cm": float(REFERENCE_PLANT_SPACING_CM),
            "gt_total_plants": gt_total,
            "count_err(pred-gt)": count_err,
            "abs_count_err": count_abs_err,
            "sq_count_err": count_sq_err,
            "rel_count_err": rel_count_err,
            "acc_count_micro": acc_count_micro,
        })

        r.pop("_pr_skel", None)
        r.pop("_pred_polylines", None)
        r.pop("_pred_polylines_raw", None)
        r.pop("_comp_labels", None)
        r.pop("_debug_records", None)
        r.pop("_graph_list", None)
        records.append(r)

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"No valid samples for {pred_mask_dir}")

    os.makedirs(os.path.dirname(out_per_image_csv), exist_ok=True)
    df_out = round_float_columns(df, 4)
    df_out.to_csv(out_per_image_csv, index=False, encoding="utf-8-sig")

    MAElen = float(df["abs_len_err_m"].mean())
    MSElen = float(df["sq_len_err_m2"].mean())
    RMSElen = float(math.sqrt(MSElen))
    MRElen = float(df["rel_len_err"].mean())
    ACClen = float(df["acc_len"].mean())

    gt_len_sum = float(df["gt_len_m"].sum())
    pred_len_sum = float(df["pred_len_m"].sum())
    if gt_len_sum > 1e-9:
        ACC_len_sum = 1.0 - abs(pred_len_sum - gt_len_sum) / gt_len_sum
        ACC_len_sum = float(max(0.0, ACC_len_sum))
    else:
        ACC_len_sum = 1.0 if pred_len_sum <= 1e-9 else 0.0

    MAEseg = float(df["abs_seg_err"].mean())
    MSEseg = float(df["sq_seg_err"].mean())
    RMSEseg = float(math.sqrt(MSEseg))
    MREseg = float(df["rel_seg_err"].mean())
    ACCseg = float(df["acc_seg"].mean())
    SegMatchRate = float((df["seg_err(pred-gt)"] == 0).mean())

    df_count = df.dropna(subset=["gt_total_plants", "pred_total_plants"]).copy()
    if not df_count.empty:
        y_true = df_count["gt_total_plants"].to_numpy(dtype=np.float64)
        y_pred = df_count["pred_total_plants"].to_numpy(dtype=np.float64)

        count_MAE = float(np.mean(np.abs(y_pred - y_true)))
        count_MSE = float(np.mean((y_pred - y_true) ** 2))
        count_RMSE = float(np.sqrt(count_MSE))
        count_R2 = float(safe_r2_score(y_true, y_pred))
        count_MRE = float(df_count["rel_count_err"].mean())
        count_ACC_micro_mean = float(df_count["acc_count_micro"].mean())

        gt_total_all = int(round(float(df_count["gt_total_plants"].sum())))
        pred_total_all = int(round(float(df_count["pred_total_plants"].sum())))
        sum_abs_err_all = int(round(float(df_count["abs_count_err"].sum())))
        net_bias = int(round(float((df_count["pred_total_plants"] - df_count["gt_total_plants"]).sum())))

        if gt_total_all > 0:
            ACC_total_sum = 1.0 - abs(float(pred_total_all - gt_total_all)) / float(gt_total_all)
            ACC_total_sum = float(max(0.0, min(1.0, ACC_total_sum)))
        else:
            ACC_total_sum = 1.0 if pred_total_all == 0 else 0.0
    else:
        count_MAE = 0.0
        count_MSE = 0.0
        count_RMSE = 0.0
        count_R2 = 0.0
        count_MRE = 0.0
        count_ACC_micro_mean = 0.0
        gt_total_all = 0
        pred_total_all = 0
        sum_abs_err_all = 0
        net_bias = 0
        ACC_total_sum = 0.0

    summary = pd.DataFrame([{
        "date_folder": date_folder,
        "model_name": model_name,
        "model_run_name": model_run_name,
        "n_images_row_eval": int(len(df)),
        "n_images_count_eval": int(len(df_count)),
        "count_missing_gt_csv": int(count_missing_gt),
        "count_failed_gt_csv": int(count_fail),

        "MAElen": MAElen,
        "MSElen": MSElen,
        "RMSElen": RMSElen,
        "MRElen": MRElen,
        "ACClen": ACClen,
        "GT_len_sum_m": gt_len_sum,
        "Pred_len_sum_m": pred_len_sum,
        "ACC_len_sum": ACC_len_sum,

        "MAEseg": MAEseg,
        "MSEseg": MSEseg,
        "RMSEseg": RMSEseg,
        "MREseg": MREseg,
        "ACCseg": ACCseg,
        "SegMatchRate": SegMatchRate,

        "GT_total_all": gt_total_all,
        "Pred_total_all": pred_total_all,
        "SumAbsErr_all": sum_abs_err_all,
        "NetBias(pred-gt)": net_bias,
        "ACC_total_sum": ACC_total_sum,
        "MAE_count": count_MAE,
        "MSE_count": count_MSE,
        "RMSE_count": count_RMSE,
        "R2_count": count_R2,
        "MRE_count": count_MRE,
        "ACC_count_micro_mean": count_ACC_micro_mean,
    }])

    os.makedirs(os.path.dirname(out_summary_csv), exist_ok=True)
    summary_out = round_float_columns(summary, 4)

    # 对关键指标强制保留两位小数
    two_decimal_cols = [
        'MAElen', 'RMSElen',
        'MAEseg', 'RMSEseg',
        'MAE_count', 'RMSE_count',
        'MRE_count',
        'ACC_count_micro_mean',
        'MRElen', 'MREseg',
        'GT_len_sum_m', 'Pred_len_sum_m'
    ]
    for col in two_decimal_cols:
        if col in summary_out.columns:
            summary_out[col] = summary_out[col].round(2)

    summary_out.to_csv(out_summary_csv, index=False, encoding="utf-8-sig")

    print(f"[DONE] {date_folder} | {model_run_name}")
    print(f"  Per-image CSV: {out_per_image_csv}")
    print(f"  Summary CSV  : {out_summary_csv}")

    return summary_out


# =========================================================
# 10) 主程序：循环所有日期和模型
# =========================================================
def main():
    os.makedirs(OUT_ROOT, exist_ok=True)

    date_folders = [
        d for d in os.listdir(PRED_ROOT)
        if os.path.isdir(os.path.join(PRED_ROOT, d))
    ]
    date_folders = sorted(date_folders)

    all_summary_list = []

    for date_folder in date_folders:
        date_pred_dir = os.path.join(PRED_ROOT, date_folder)

        if date_folder not in DATE_TO_GT_ROW_JSON_DIR:
            print(f"[SKIP] {date_folder}: not found in DATE_TO_GT_ROW_JSON_DIR")
            continue
        if date_folder not in DATE_TO_GT_COUNT_CSV:
            print(f"[SKIP] {date_folder}: not found in DATE_TO_GT_COUNT_CSV")
            continue

        gt_row_json_dir = DATE_TO_GT_ROW_JSON_DIR[date_folder]
        gt_count_csv = DATE_TO_GT_COUNT_CSV[date_folder]

        model_run_dirs = [
            d for d in os.listdir(date_pred_dir)
            if os.path.isdir(os.path.join(date_pred_dir, d))
        ]
        model_run_dirs = sorted(model_run_dirs)

        if not model_run_dirs:
            print(f"[SKIP] {date_folder}: no model folders found")
            continue

        print(f"\n========== Processing date folder: {date_folder} ==========")

        for model_run_name in model_run_dirs:
            pred_mask_dir = os.path.join(date_pred_dir, model_run_name)
            model_name = infer_model_name(model_run_name)

            run_out_dir = os.path.join(OUT_ROOT, date_folder, model_run_name)
            plant_out_root = os.path.join(run_out_dir, "plant_exports")

            out_per_image_csv = os.path.join(run_out_dir, f"{model_run_name}_per_image.csv")
            out_summary_csv = os.path.join(run_out_dir, f"{model_run_name}_summary.csv")

            try:
                summary_df = evaluate_one_run(
                    pred_mask_dir=pred_mask_dir,
                    gt_row_json_dir=gt_row_json_dir,
                    gt_count_csv=gt_count_csv,
                    out_per_image_csv=out_per_image_csv,
                    out_summary_csv=out_summary_csv,
                    plant_out_root=plant_out_root,
                    rgb_dir=RGB_DIR,
                    date_folder=date_folder,
                    model_name=model_name,
                    model_run_name=model_run_name,
                )
                all_summary_list.append(summary_df)
            except Exception as e:
                print(f"[FAIL] {date_folder} | {model_run_name}: {e}")

    if not all_summary_list:
        raise RuntimeError("No successful evaluation results were produced.")

    all_summary = pd.concat(all_summary_list, ignore_index=True)
    all_summary = round_float_columns(all_summary, 4)

    all_summary_csv = os.path.join(OUT_ROOT, "ALL_dates_models_summary.csv")
    all_summary.to_csv(all_summary_csv, index=False, encoding="utf-8-sig")

    pivot_targets = [
        "ACClen",
        "ACCseg",
        "ACC_total_sum",
        "MAE_count",
        "RMSE_count",
        "R2_count",
    ]

    for metric in pivot_targets:
        if metric in all_summary.columns:
            pivot = all_summary.pivot_table(
                index="model_name",
                columns="date_folder",
                values=metric,
                aggfunc="first"
            )
            pivot = pivot.round(4)
            pivot_path = os.path.join(OUT_ROOT, f"pivot_{metric}.csv")
            pivot.to_csv(pivot_path, encoding="utf-8-sig")

    print("\n========== ALL DONE ==========")
    print(f"All summary CSV: {all_summary_csv}")
    print(f"Output root    : {OUT_ROOT}")


if __name__ == "__main__":
    main()