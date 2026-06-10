# -*- coding: utf-8 -*-
"""
eval_mosaic_overlap_mask_rowcount_with_boxes.py

功能：
1) 将带重叠的 mask tiles 按 overlap 方式拼接成整图二值 mask
2) 对整图二值 mask 做 skeletonize 细化，提取每一条烟草行的主路径 polyline
3) 根据参考株距（cm）和 GSD（cm/px）换算得到 spacing_px
4) 沿每条 polyline 按 spacing_px 等间距采样，确定植株中心位置
5) 在 RGB 大图上以植株中心点为中心画圆点（植株标识）
6) 在 RGB 大图上叠加预测 mask 半透明图层，并绘制 tile 切割线（绿色/红色交替）
7) 保存：
   - 拼接后的整图二值 mask
   - 细化后的骨架图
   - 植株圆点叠加后的 RGB 图
   - mask 覆盖 + 切割线叠加图
   - 植株中心点 csv
   - summary 汇总 csv

依赖：
pip install numpy opencv-python scikit-image pandas rasterio
"""

import os
import re
import glob
import json
import math
import heapq
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
import cv2
from skimage.morphology import skeletonize

try:
    import rasterio
    HAS_RASTERIO = True
except Exception:
    HAS_RASTERIO = False


# =========================
# 1) 配置区（改这里）
# =========================

# 预测 mask tile 文件夹
PRED_MASK_DIR = r"C:\Users\GIV\Project\winproject\DL_vineyard_segmentation_study-main\DL_vineyard_segmentation_study-main\finalpredictions\629plot\unet_bn_train678valplotmask151"

# 整图 GT 行长 json（Labelme）
GT_MOSAIC_JSON = r"C:\Users\GIV\Data\pinjie\629-50\rgbplot\629plot.json"

# 整图 RGB 大图（用于画植株框）
RGB_MOSAIC_PATH = r"C:\Users\GIV\Data\pinjie\629-50\rgbplot\629plot.tif"

# 输出：summary csv
OUT_SUMMARY_CSV = r"629result\train678mosaic_overlap_row_count_summary.csv"

# 输出：拼接后的 mask 大图（0/255）
OUT_STITCHED_MASK = r"629result\train678_stitched_pred_mosaic_mask.tif"

# 输出：细化后的骨架图（0/255）
OUT_SKELETON_MASK = r"629result\train678_skeleton_mask.tif"

# 输出：最终植株圆点叠加到 RGB 大图上的结果（替代原矩形框图）
OUT_RGB_DOT_VIS = r"629result\train678_rgb_with_plant_dots.jpg"

# 输出：mask 覆盖 + 切割线叠加图
OUT_RGB_MASK_OVERLAY = r"629result\train678_rgb_mask_overlay.jpg"

# 输出：植株中心点坐标 csv
OUT_PLANT_POINTS_CSV = r"629result\train678_plant_points.csv"

# 是否保存各项结果
SAVE_STITCHED_MASK = True
SAVE_SKELETON_MASK = True
SAVE_RGB_DOT_VIS = True          # 植株圆点图
SAVE_RGB_MASK_OVERLAY = True     # 新增：mask叠加+切割线图
SAVE_PLANT_POINTS_CSV = True

# 整图实测株数（只有一个数字）
GT_TOTAL_PLANTS_SINGLE = 4176

# ---- tile 与 overlap 参数 ----
TILE_W = 1024
TILE_H = 1024

# 80 像素重叠，不是 stride=80
OVERLAP_X = 80
OVERLAP_Y = 80
STRIDE_X = TILE_W - OVERLAP_X   # 944
STRIDE_Y = TILE_H - OVERLAP_Y   # 944

# mask 二值化阈值
MASK_THRESH = 128

# 株距（cm）与 GSD（cm/px）
REFERENCE_PLANT_SPACING_CM = 62
MANUAL_GSD_CM_PER_PX = 1.34

# GT linestrip 过滤
GT_POLY_SHAPE_TYPE = "linestrip"
GT_POLY_LABEL = None   # None 表示不过滤 label

# 预测 polyline 提取参数
MIN_COMP_PIXELS = 10
SMOOTH_WINDOW = 7
ALLOW_LOOP_COMPONENT = True

# 植株圆点参数（替代矩形框）
PLANT_POINT_RADIUS = 6            # 圆点半径
PLANT_POINT_COLOR = (0, 0, 255)   # 红色（BGR）
PLANT_POINT_THICKNESS = -1        # -1 表示填充圆

# mask 覆盖参数（类似 finalmodel4.py）
MASK_OVERLAY_COLOR = (230, 240, 245)   # 浅青色（BGR）
MASK_OVERLAY_ALPHA = 0.80              # 透明度

# tile 切割线参数
TILE_GRID_THICKNESS = 2
TILE_GRID_COLORS = [(0, 255, 0), (0, 0, 255)]   # 绿色、红色（BGR）交替

MASK_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy")
TILE_PAT = re.compile(
    r"__([0-9]+)__([0-9]+)\.(png|jpg|jpeg|tif|tiff|bmp|npy)$",
    re.IGNORECASE
)


# =========================
# 2) 基础 IO
# =========================
def list_files_recursive(root: str, exts):
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(root, "**", f"*{e}"), recursive=True))
    return sorted(files)


def parse_col_row(fname: str) -> Optional[Tuple[int, int]]:
    m = TILE_PAT.search(fname)
    if not m:
        return None
    col = int(m.group(1))
    row = int(m.group(2))
    return col, row


def load_mask(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".npy":
        arr = np.load(path)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return arr

    if ext in (".tif", ".tiff") and HAS_RASTERIO:
        with rasterio.open(path) as src:
            a = src.read(1)
        return a

    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise RuntimeError(f"Failed to read: {path}")
    if a.ndim == 3:
        a = a[..., 0]
    return a


def load_rgb_image(path: str) -> np.ndarray:
    """
    读取 RGB 大图。
    若为 tif/tiff 且装了 rasterio，则优先用 rasterio 读取；
    否则用 cv2.imread 读取。
    """
    ext = os.path.splitext(path)[1].lower()

    if ext in (".tif", ".tiff") and HAS_RASTERIO:
        with rasterio.open(path) as src:
            arr = src.read()  # (C, H, W)
            arr = np.transpose(arr, (1, 2, 0))  # -> (H, W, C)

            if arr.shape[2] >= 3:
                arr = arr[:, :, :3]
            else:
                arr = np.repeat(arr[:, :, :1], 3, axis=2)

            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)

            # rasterio 通常读取为 RGB，转为 BGR 以兼容 cv2 的保存/画图颜色习惯
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            return arr

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read RGB image: {path}")
    return img


def binarize_u8(arr: np.ndarray) -> np.ndarray:
    """输出 uint8 0/255，便于 max 融合"""
    b = (arr.astype(np.float32) >= MASK_THRESH)
    return (b.astype(np.uint8) * 255)


def save_mask_u8(path: str, mask_u8: np.ndarray):
    """保存单通道 0/255 图像"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ok = cv2.imwrite(path, mask_u8)
    if not ok:
        raise RuntimeError(f"Failed to save image: {path}")


def save_image(path: str, img: np.ndarray):
    """保存彩色图或灰度图"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ok = cv2.imwrite(path, img)
    if not ok:
        raise RuntimeError(f"Failed to save image: {path}")


def get_mosaic_size_from_labelme_json(json_path: str) -> Tuple[int, int]:
    """从整图 Labelme JSON 中读取 imageWidth / imageHeight"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    w = data.get("imageWidth", None)
    h = data.get("imageHeight", None)

    if w is None or h is None:
        raise RuntimeError(f"Labelme JSON 中缺少 imageWidth / imageHeight: {json_path}")

    return int(w), int(h)


# =========================
# 3) overlap 拼接整图 mask（max/OR 融合）
# =========================
def stitch_mask_tiles_overlap(mask_dir: str, mosaic_w: int, mosaic_h: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    overlap 拼接：
      mosaic[y:y+tile, x:x+tile] = max(mosaic, tile)   # OR/max 融合

    输入：
      mask_dir   : tile 文件夹
      mosaic_w/h : 整图真实宽高（来自 GT Labelme JSON）

    返回：
      mosaic_u8  : uint8 0/255 的整图 mask
      mosaic_bin : bool 整图 mask
    """
    files = list_files_recursive(mask_dir, MASK_EXTS)
    if not files:
        raise RuntimeError(f"No mask tiles found: {mask_dir}")

    mosaic = np.zeros((mosaic_h, mosaic_w), dtype=np.uint8)

    used = 0
    skipped_name = 0
    skipped_out = 0

    for f in files:
        rc = parse_col_row(os.path.basename(f))
        if rc is None:
            skipped_name += 1
            continue

        col, row = rc
        x0 = col * STRIDE_X
        y0 = row * STRIDE_Y

        a = load_mask(f)
        if a.shape[0] != TILE_H or a.shape[1] != TILE_W:
            raise RuntimeError(
                f"Tile size mismatch: {f} got {a.shape}, expected {(TILE_H, TILE_W)}"
            )

        tile_u8 = binarize_u8(a)

        # tile 左上角完全落在整图外
        if x0 >= mosaic_w or y0 >= mosaic_h:
            skipped_out += 1
            continue

        # 裁到整图范围内（右下角边界 tile）
        x1 = min(x0 + TILE_W, mosaic_w)
        y1 = min(y0 + TILE_H, mosaic_h)

        valid_w = x1 - x0
        valid_h = y1 - y0

        if valid_w <= 0 or valid_h <= 0:
            skipped_out += 1
            continue

        patch = mosaic[y0:y1, x0:x1]
        tile_crop = tile_u8[:valid_h, :valid_w]

        mosaic[y0:y1, x0:x1] = np.maximum(patch, tile_crop)
        used += 1

    if used == 0:
        raise RuntimeError(
            "No tiles were stitched. "
            "请检查：文件命名是否为 __col__row，以及 stride 是否与切图一致。"
        )

    mosaic_bin = (mosaic > 0)

    print(
        f"[OK] stitched tiles={used}, skipped_name={skipped_name}, skipped_out={skipped_out}, "
        f"mosaic shape={mosaic.shape}, stride=({STRIDE_X},{STRIDE_Y})"
    )
    return mosaic, mosaic_bin


# =========================
# 4) GT：整图 JSON 行长/行段数
# =========================
def _polyline_length(points: List[List[float]]) -> float:
    if not points or len(points) < 2:
        return 0.0
    L = 0.0
    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        L += math.hypot(float(x2 - x1), float(y2 - y1))
    return float(L)


def parse_labelme_poly_stats(
    json_path: str,
    shape_type: str = "linestrip",
    label_filter: Optional[str] = None
) -> Tuple[float, int]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    total_len = 0.0
    count = 0
    for shp in data.get("shapes", []):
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


# =========================
# 5) skeleton -> polylines（主路径）
# =========================
_NEI8 = [
    (-1, -1), (0, -1), (1, -1),
    (-1,  0),          (1,  0),
    (-1,  1), (0,  1), (1,  1)
]


def _component_nodes(comp01: np.ndarray) -> List[Tuple[int, int]]:
    ys, xs = np.where(comp01 > 0)
    return list(zip(xs.tolist(), ys.tolist()))


def _build_graph(nodes):
    s = set(nodes)
    adj = {}
    for (x, y) in nodes:
        nbs = []
        for dx, dy in _NEI8:
            xx, yy = x + dx, y + dy
            if (xx, yy) in s:
                nbs.append((xx, yy))
        adj[(x, y)] = nbs
    return adj


def _find_endpoints(adj):
    return [p for p, nbs in adj.items() if len(nbs) == 1]


def _farthest_pair(points):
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


def _edge_weight(a, b):
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return math.sqrt(2) if (dx == 1 and dy == 1) else 1.0


def _dijkstra_path(adj, start, goal):
    pq = [(0.0, start)]
    dist = {start: 0.0}
    prev = {}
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


def _smooth_points_xy(points_xy: List[Tuple[int, int]], win: int) -> List[Tuple[float, float]]:
    if not points_xy or len(points_xy) < 3 or win <= 1:
        return [(float(x), float(y)) for x, y in points_xy]

    win = max(3, win | 1)  # 保证奇数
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


def extract_pred_polylines_from_mask(pred_bin: np.ndarray):
    """
    从整图二值 mask 中提取骨架及每条烟草行主路径 polyline

    返回：
      polylines_smooth: List[List[(x,y)]]
      sk_u8           : 骨架图（0/255）
    """
    pr_skel = skeletonize(pred_bin)
    sk_u8 = (pr_skel.astype(np.uint8) > 0).astype(np.uint8) * 255

    num_labels, labels = cv2.connectedComponents(sk_u8, connectivity=8)
    labels = labels.astype(np.int32)

    polylines_smooth = []

    for lab in range(1, num_labels):
        comp01 = (labels == lab).astype(np.uint8)
        if int(comp01.sum()) < MIN_COMP_PIXELS:
            continue

        nodes = _component_nodes(comp01)
        if len(nodes) < 2:
            continue

        adj = _build_graph(nodes)
        endpoints = _find_endpoints(adj)

        if len(endpoints) >= 2:
            pair = _farthest_pair(endpoints)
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

        poly_sm = _smooth_points_xy(path, SMOOTH_WINDOW)
        polylines_smooth.append(poly_sm)

    return polylines_smooth, sk_u8


# =========================
# 6) 沿 polyline 按株距采样植株中心点
# =========================
def point_at_distance_on_polyline(poly, dist_target: float):
    """
    返回 polyline 上距离起点 dist_target 的点
    """
    if len(poly) == 0:
        return None
    if len(poly) == 1:
        return poly[0]

    acc = 0.0
    for i in range(len(poly) - 1):
        x1, y1 = poly[i]
        x2, y2 = poly[i + 1]
        seg_len = math.hypot(x2 - x1, y2 - y1)

        if seg_len <= 1e-8:
            continue

        if acc + seg_len >= dist_target:
            ratio = (dist_target - acc) / seg_len
            x = x1 + ratio * (x2 - x1)
            y = y1 + ratio * (y2 - y1)
            return (float(x), float(y))

        acc += seg_len

    return poly[-1]


def sample_plant_points_on_polyline(poly, spacing_px: float):
    """
    在一条行 polyline 上按 spacing_px 等间距采样植株中心点
    对应计数公式：floor(L / spacing_px) + 1
    """
    L = _polyline_length_xy(poly)
    if L <= 1e-6:
        return []

    n_plants = int(math.floor(L / spacing_px) + 1)
    pts = []
    for k in range(n_plants):
        d = k * spacing_px
        pt = point_at_distance_on_polyline(poly, d)
        if pt is not None:
            pts.append(pt)
    return pts


# =========================
# 7) 植株圆点绘制（替代原矩形框）
# =========================
def draw_plant_dots_on_rgb(rgb_img, plant_points, radius=6, color=(0, 0, 255), thickness=-1):
    """
    在 RGB 大图上以植株中心点为中心画圆点
    """
    vis = rgb_img.copy()
    for (x, y) in plant_points:
        cx = int(round(x))
        cy = int(round(y))
        cv2.circle(vis, (cx, cy), radius, color, thickness, lineType=cv2.LINE_AA)
    return vis


# =========================
# 8) 新增：mask 半透明覆盖图及 tile 切割线绘制
# =========================
def draw_mask_overlay_on_rgb(bg: np.ndarray, mask01: np.ndarray,
                             color=(200, 255, 200), alpha: float = 0.35) -> np.ndarray:
    """
    在 RGB 图像上叠加二值掩码的半透明颜色层
    bg      : 原始 RGB 图像 (H,W,3) BGR
    mask01  : 二值掩码 (H,W), True/False 或 0/1
    color   : 叠加颜色 (B,G,R)
    alpha   : 透明度 (0~1)
    """
    out = bg.copy()
    mask_idx = (mask01 > 0)

    overlay = np.zeros_like(out, dtype=np.uint8)
    overlay[mask_idx] = color

    # 只在 mask 区域融合
    out[mask_idx] = cv2.addWeighted(
        out[mask_idx], 1 - alpha,
        overlay[mask_idx], alpha,
        0
    )
    return out


def draw_tile_grid(rgb_img: np.ndarray,
                   mosaic_w: int, mosaic_h: int,
                   tile_w: int, tile_h: int,
                   stride_x: int, stride_y: int,
                   thickness: int = 2,
                   color_cycle: List[Tuple[int, int, int]] = [(0, 255, 0), (0, 0, 255)]) -> np.ndarray:
    """
    在 RGB 图像上绘制 tile 网格线（根据 stride 和 tile 尺寸）
    颜色按照行优先顺序交替
    """
    out = rgb_img.copy()
    idx = 0
    y = 0
    while y < mosaic_h:
        x = 0
        while x < mosaic_w:
            x1 = x
            y1 = y
            x2 = min(x + tile_w, mosaic_w) - 1
            y2 = min(y + tile_h, mosaic_h) - 1
            color = color_cycle[idx % len(color_cycle)]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
            idx += 1
            x += stride_x
        y += stride_y
    return out


# =========================
# 9) 指标
# =========================
def bounded_acc_sum(pred_total: float, gt_total: float) -> float:
    if gt_total <= 0:
        return 1.0 if pred_total <= 0 else 0.0
    return max(0.0, 1.0 - abs(pred_total - gt_total) / gt_total)


# =========================
# 10) 主程序
# =========================
def main():
    # 1) 从整图 Labelme JSON 读取真实宽高
    mosaic_w, mosaic_h = get_mosaic_size_from_labelme_json(GT_MOSAIC_JSON)
    print(f"[OK] Mosaic size from GT json: W={mosaic_w}, H={mosaic_h}")

    # 2) overlap 拼接整图 pred mask
    pred_mosaic_u8, pred_mosaic_bin = stitch_mask_tiles_overlap(PRED_MASK_DIR, mosaic_w, mosaic_h)

    # 3) 保存拼接后的整图 mask
    if SAVE_STITCHED_MASK:
        save_mask_u8(OUT_STITCHED_MASK, pred_mosaic_u8)
        print(f"[OK] Saved stitched mask: {OUT_STITCHED_MASK}")

    # 4) GT：整图 JSON 行长/段数
    gt_len_sum_px, gt_seg_sum = parse_labelme_poly_stats(
        GT_MOSAIC_JSON,
        shape_type=GT_POLY_SHAPE_TYPE,
        label_filter=GT_POLY_LABEL
    )
    print(f"[OK] GT mosaic | len_px={gt_len_sum_px:.4f}, seg={gt_seg_sum}")

    # 5) Pred：整图 skeleton / polylines
    pred_polylines, skeleton_u8 = extract_pred_polylines_from_mask(pred_mosaic_bin)
    pred_len_sum_px = float(sum(_polyline_length_xy(p) for p in pred_polylines))
    pred_seg = int(len(pred_polylines))

    # 保存骨架图
    if SAVE_SKELETON_MASK:
        save_mask_u8(OUT_SKELETON_MASK, skeleton_u8)
        print(f"[OK] Saved skeleton mask: {OUT_SKELETON_MASK}")

    # 6) 行长指标（整图）
    acc_len_sum = bounded_acc_sum(pred_len_sum_px, gt_len_sum_px)

    # 7) 计数（整图：segment-wise vs global-quantized）
    spacing_px = float(REFERENCE_PLANT_SPACING_CM) / float(MANUAL_GSD_CM_PER_PX)

    # --- segment-wise ---
    pred_total_plants_segwise = 0
    pred_lengths_px = []

    for poly in pred_polylines:
        L = _polyline_length_xy(poly)
        if L > 1e-6:
            pred_lengths_px.append(L)
            pred_total_plants_segwise += int(math.floor(L / spacing_px) + 1)

    # --- global-quantized ---
    pred_sum_len_px = float(sum(pred_lengths_px))
    pred_n_rows = int(len(pred_lengths_px))
    pred_total_plants_global = int(math.floor(pred_sum_len_px / spacing_px) + pred_n_rows)

    # 8) 显式计算植株位置（按每条行 polyline 等间距采样）
    all_plant_points = []
    plant_rows = []

    for row_id, poly in enumerate(pred_polylines, start=1):
        row_points = sample_plant_points_on_polyline(poly, spacing_px)

        # 如果你想统一每行方向（例如都从左到右），可以取消下面代码
        # if len(row_points) >= 2 and row_points[0][0] > row_points[-1][0]:
        #     row_points = row_points[::-1]

        for plant_id_in_row, (x, y) in enumerate(row_points, start=1):
            all_plant_points.append((x, y))
            plant_rows.append({
                "row_id": row_id,
                "plant_id_in_row": plant_id_in_row,
                "x": x,
                "y": y
            })

    # 保存植株点坐标 csv
    if SAVE_PLANT_POINTS_CSV:
        os.makedirs(os.path.dirname(OUT_PLANT_POINTS_CSV) or ".", exist_ok=True)
        pd.DataFrame(plant_rows).to_csv(OUT_PLANT_POINTS_CSV, index=False, encoding="utf-8-sig")
        print(f"[OK] Saved plant points csv: {OUT_PLANT_POINTS_CSV}")

    # 9) 在 RGB 大图上画植株圆点（替代原矩形框）
    if SAVE_RGB_DOT_VIS:
        rgb_img = load_rgb_image(RGB_MOSAIC_PATH)
        rgb_dot = draw_plant_dots_on_rgb(
            rgb_img,
            all_plant_points,
            radius=PLANT_POINT_RADIUS,
            color=PLANT_POINT_COLOR,
            thickness=PLANT_POINT_THICKNESS
        )
        save_image(OUT_RGB_DOT_VIS, rgb_dot)
        print(f"[OK] Saved RGB plant dots visualization: {OUT_RGB_DOT_VIS}")

    # 10) 新增：生成 mask 覆盖 + tile 切割线图
    if SAVE_RGB_MASK_OVERLAY:
        rgb_img = load_rgb_image(RGB_MOSAIC_PATH) if 'rgb_img' not in locals() else rgb_img
        # 先叠加半透明 mask
        overlay_img = draw_mask_overlay_on_rgb(
            rgb_img,
            pred_mosaic_bin,  # 布尔掩码
            color=MASK_OVERLAY_COLOR,
            alpha=MASK_OVERLAY_ALPHA
        )
        # # 再绘制 tile 切割线
        # final_overlay = draw_tile_grid(
        #     overlay_img,
        #     mosaic_w, mosaic_h,
        #     TILE_W, TILE_H,
        #     STRIDE_X, STRIDE_Y,
        #     thickness=TILE_GRID_THICKNESS,
        #     color_cycle=TILE_GRID_COLORS
        # )
        #save_image(OUT_RGB_MASK_OVERLAY, final_overlay)
        save_image(OUT_RGB_MASK_OVERLAY, overlay_img)
        print(f"[OK] Saved RGB mask overlay with tile grid: {OUT_RGB_MASK_OVERLAY}")

    # GT（整图一个数字）
    gt_total_plants = int(GT_TOTAL_PLANTS_SINGLE)

    # 两种 ACC（有界，0~1）
    acc_count_segwise = bounded_acc_sum(pred_total_plants_segwise, gt_total_plants)
    acc_count_global = bounded_acc_sum(pred_total_plants_global, gt_total_plants)

    # 显式点数（应该与 segment-wise 一致）
    pred_total_plants_points = len(all_plant_points)
    err_points = pred_total_plants_points - gt_total_plants

    # 误差
    err_segwise = pred_total_plants_segwise - gt_total_plants
    err_global = pred_total_plants_global - gt_total_plants

    # 11) 保存 summary
    os.makedirs(os.path.dirname(OUT_SUMMARY_CSV) or ".", exist_ok=True)

    summary = pd.DataFrame([{
        "mosaic_w": mosaic_w,
        "mosaic_h": mosaic_h,

        "tile_w": TILE_W,
        "tile_h": TILE_H,
        "overlap_x": OVERLAP_X,
        "overlap_y": OVERLAP_Y,
        "stride_x": STRIDE_X,
        "stride_y": STRIDE_Y,

        "GT_len_sum_px": gt_len_sum_px,
        "Pred_len_sum_px": pred_len_sum_px,
        "ACC_len_sum": acc_len_sum,

        "GT_segments_mosaic_json": gt_seg_sum,
        "Pred_segments_mosaic": pred_seg,

        "gsd_cm_per_px": float(MANUAL_GSD_CM_PER_PX),
        "reference_spacing_cm": float(REFERENCE_PLANT_SPACING_CM),
        "spacing_px": spacing_px,

        "GT_total_plants_single": gt_total_plants,

        # segment-wise
        "Pred_total_plants_segwise": pred_total_plants_segwise,
        "ACC_count_segwise": acc_count_segwise,
        "Count_err_segwise(pred-gt)": err_segwise,

        # global-quantized
        "Pred_total_plants_global": pred_total_plants_global,
        "ACC_count_global": acc_count_global,
        "Count_err_global(pred-gt)": err_global,

        # 显式采样点数
        "Pred_total_plants_from_points": pred_total_plants_points,
        "Count_err_points(pred-gt)": err_points,

        # 诊断项
        "Pred_sum_len_px_for_count": pred_sum_len_px,
        "Pred_n_rows_for_count": pred_n_rows,

        # 输出文件
        "stitched_mask_path": OUT_STITCHED_MASK if SAVE_STITCHED_MASK else "",
        "skeleton_mask_path": OUT_SKELETON_MASK if SAVE_SKELETON_MASK else "",
        "rgb_dot_vis_path": OUT_RGB_DOT_VIS if SAVE_RGB_DOT_VIS else "",
        "rgb_mask_overlay_path": OUT_RGB_MASK_OVERLAY if SAVE_RGB_MASK_OVERLAY else "",
        "plant_points_csv": OUT_PLANT_POINTS_CSV if SAVE_PLANT_POINTS_CSV else "",
    }])

    summary.to_csv(OUT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n=== Mosaic Row-length ===")
    print(f"GT_len_sum_px   = {gt_len_sum_px:.4f}")
    print(f"Pred_len_sum_px = {pred_len_sum_px:.4f}")
    print(f"ACC_len_sum     = {acc_len_sum:.4f}")

    print("\n=== Mosaic Count ===")
    print(f"GT_total_plants = {gt_total_plants}")
    print(f"Pred_total_segwise = {pred_total_plants_segwise} | ACC_segwise = {acc_count_segwise:.4f} | err = {err_segwise}")
    print(f"Pred_total_global  = {pred_total_plants_global} | ACC_global  = {acc_count_global:.4f} | err = {err_global}")
    print(f"Pred_total_points  = {pred_total_plants_points} | err = {err_points}")
    print(f"[Diag] sum_len_px={pred_sum_len_px:.2f}, n_rows={pred_n_rows}, spacing_px={spacing_px:.4f}")

    print(f"\n[OK] Saved summary: {OUT_SUMMARY_CSV}")


if __name__ == "__main__":
    main()