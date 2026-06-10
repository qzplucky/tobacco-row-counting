# -*- coding: utf-8 -*-
'''
验证工具模块，包含训练时验证所需的函数

Row-length metric is aligned to GTpolyline + Predpolyline strategy:

- GT length: polyline (Labelme linestrip) path length (precomputed in gt_cache_json)
- Pred length: Pred mask -> binarize -> skimage.skeletonize -> per-component main-path polyline ->
              polyline path length (sum of Euclidean distances along ordered path)

Line-segment-count metrics are REMOVED by request.

Reported row-length metrics (dataset-level):
  - MAElen, MRElen, ACClen

Pixel-level metrics:
  - precision, recall, f1, accuracy, iou, dice

Relative-error conventions when GT==0 (to avoid inf/nan):
- if GT==0 and Pred==0: RE=0, ACC=1
- if GT==0 and Pred>0 : RE=1, ACC=0
'''

import os
import json
import math
import numpy as np
import cv2
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from scipy.ndimage import gaussian_filter
import tqdm
from PIL import Image

# Skeletonization
from skimage.morphology import skeletonize

from utils.tf_writer import build_tb_frame

np.seterr(divide='ignore', invalid='ignore')


# =========================
# 1) Pred polyline-length from mask (no small-component filtering)
# =========================
_NEI8 = [(-1, -1), (0, -1), (1, -1),
         (-1,  0),          (1,  0),
         (-1,  1), (0,  1), (1,  1)]

# Smoothing window for Pred polyline length (to align with row_plantval... "smooth length")
# - win<=1: no smoothing (legacy behavior)
# - win>1 : moving-average on (x,y) with edge padding; output float coords
def _smooth_points_xy(points_xy, win: int):
    if points_xy is None or len(points_xy) < 3 or win is None or int(win) <= 1:
        return [(float(x), float(y)) for (x, y) in points_xy] if points_xy else []
    win = int(win)
    win = max(3, win | 1)  # force odd and >=3

    xs = np.array([p[0] for p in points_xy], dtype=np.float32)
    ys = np.array([p[1] for p in points_xy], dtype=np.float32)

    pad = win // 2
    xs_pad = np.pad(xs, (pad, pad), mode="edge")
    ys_pad = np.pad(ys, (pad, pad), mode="edge")
    ker = np.ones(win, dtype=np.float32) / float(win)

    xs2 = np.convolve(xs_pad, ker, mode="valid")
    ys2 = np.convolve(ys_pad, ker, mode="valid")
    return [(float(x), float(y)) for x, y in zip(xs2, ys2)]

def skeletonize_bin(mask01: np.ndarray) -> np.ndarray:
    """Input: 0/1 or 0/255 mask. Output: 0/1 uint8 skeleton (skimage)."""
    m = (mask01 > 0).astype(bool)
    sk = skeletonize(m)
    return sk.astype(np.uint8)


def _edge_weight(a, b) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    if dx == 1 and dy == 1:
        return math.sqrt(2)
    return 1.0


def _component_nodes(comp01: np.ndarray):
    ys, xs = np.where(comp01 > 0)
    return list(zip(xs.tolist(), ys.tolist()))  # [(x,y),...]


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
    # endpoints: degree == 1
    return [p for p, nbs in adj.items() if len(nbs) == 1]


def _farthest_pair(points):
    if points is None or len(points) < 2:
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


def _dijkstra_path(adj, start, goal):
    # shortest path on skeleton graph between two nodes
    import heapq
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


def _polyline_length_points(points_xy):
    if points_xy is None or len(points_xy) < 2:
        return 0.0
    L = 0.0
    for i in range(len(points_xy) - 1):
        x1, y1 = points_xy[i]
        x2, y2 = points_xy[i + 1]
        L += math.hypot(x2 - x1, y2 - y1)
    return float(L)


def pred_total_polyline_len(mask01: np.ndarray, connectivity: int = 8, smooth_window: int = 1) -> float:
    """Pred mask -> skeleton -> per-component main-path polyline length (sum over components).

    No filtering on component size (to align with previous methods).
    """
    sk = skeletonize_bin(mask01)  # 0/1 uint8
    if sk.sum() == 0:
        return 0.0

    sk_u8 = (sk > 0).astype(np.uint8) * 255
    num_labels, labels = cv2.connectedComponents(sk_u8, connectivity=connectivity)

    total = 0.0
    for lab in range(1, num_labels):
        comp01 = (labels == lab).astype(np.uint8)
        nodes = _component_nodes(comp01)
        if len(nodes) < 2:
            # single pixel => length 0
            continue

        adj = _build_graph(nodes)
        endpoints = _find_endpoints(adj)

        if len(endpoints) >= 2:
            pair = _farthest_pair(endpoints)
        else:
            # loop/no endpoints: fall back to farthest nodes
            pair = _farthest_pair(nodes)

        if pair is None:
            continue
        s, t = pair
        path = _dijkstra_path(adj, s, t)
        if path is None or len(path) < 2:
            continue
        path_xy = _smooth_points_xy(path, smooth_window)
        total += _polyline_length_points(path_xy)

    return float(total)

def get_next_run_number(base_dir):
    """
    获取下一个运行序号（与原项目保持兼容）。
    """
    if not os.path.exists(base_dir):
        return 1

    max_num = 0
    for entry in os.listdir(base_dir):
        if os.path.isdir(os.path.join(base_dir, entry)) and entry.startswith('run_'):
            try:
                num = int(entry.split('_')[1])
                if num > max_num:
                    max_num = num
            except (ValueError, IndexError):
                continue
    return max_num + 1

# =========================
# 2) Save prediction masks (kept)
# =========================
def save_single_subimage(pred_mask_dict, dest_dir):
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)

    pred_mask = pred_mask_dict['mask']
    name = pred_mask_dict['name']

    if len(pred_mask.shape) > 2:
        pred_mask = pred_mask.squeeze()
    pred_mask = (pred_mask * 255).astype(np.uint8)
    save_path = os.path.join(dest_dir, f"{name}.png")
    image = Image.fromarray(pred_mask)
    image.convert('RGB')
    image.save(save_path)
    print(f"已保存子图像预测结果: {save_path}")


# =========================
# 3) Logits -> binary label
# =========================
def logit2label(logits, thres=0.5, smooth_sigma=1.0):
    probs = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)

    if smooth_sigma is not None and smooth_sigma > 0:
        if probs.ndim == 4:
            probs = gaussian_filter(probs, sigma=(0, 0, smooth_sigma, smooth_sigma))
        elif probs.ndim == 3:
            probs = gaussian_filter(probs, sigma=(0, smooth_sigma, smooth_sigma))
        elif probs.ndim == 2:
            probs = gaussian_filter(probs, sigma=(smooth_sigma, smooth_sigma))

    bin_mask = (probs >= thres).astype(np.uint8)
    return bin_mask


# =========================
# 4) Pixel-level evaluation
# =========================
def evaluation(gtArray, predArray):
    if torch.is_tensor(gtArray):
        gtArray = gtArray.detach().cpu().numpy()
    if torch.is_tensor(predArray):
        predArray = predArray.detach().cpu().numpy()

    gt = gtArray.flatten().astype(np.uint8)
    pr = predArray.flatten().astype(np.uint8)

    tp = np.sum((pr == 1) & (gt == 1))
    fp = np.sum((pr == 1) & (gt == 0))
    fn = np.sum((pr == 0) & (gt == 1))

    precision = precision_score(gt, pr, zero_division=0)
    recall    = recall_score(gt, pr, zero_division=0)
    f1        = f1_score(gt, pr, zero_division=0)
    acc       = accuracy_score(gt, pr)

    eps  = 1e-7
    iou  = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)

    return {
        'precision': float(precision),
        'recall'   : float(recall),
        'f1'       : float(f1),
        'accuracy' : float(acc),
        'iou'      : float(iou),
        'dice'     : float(dice),
    }


def _load_gt_cache(gt_cache_or_path):
    if gt_cache_or_path is None:
        return None
    if isinstance(gt_cache_or_path, dict):
        return gt_cache_or_path
    if isinstance(gt_cache_or_path, str):
        with open(gt_cache_or_path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise TypeError("gt_cache must be dict or json path or None")


def _rel_and_acc(abs_err: np.ndarray, gt: np.ndarray, pred: np.ndarray):
    """Vectorized RE/ACC with conventions."""
    abs_err = abs_err.astype(np.float32)
    gt = gt.astype(np.float32)
    pred = pred.astype(np.float32)

    rel = np.zeros_like(abs_err, dtype=np.float32)
    acc = np.zeros_like(abs_err, dtype=np.float32)

    gt_pos = gt > 0
    rel[gt_pos] = abs_err[gt_pos] / gt[gt_pos]
    acc[gt_pos] = 1.0 - rel[gt_pos]

    gt_zero = ~gt_pos
    both_zero = gt_zero & (pred == 0)
    pred_pos  = gt_zero & (pred > 0)
    rel[both_zero] = 0.0
    acc[both_zero] = 1.0
    rel[pred_pos] = 1.0
    acc[pred_pos] = 0.0

    return rel, acc


def eval_net(model, loader, device, criterion, writer, epoch,
             save_flag=False, gt_cache=None, pred_len_smooth_window: int = 1):
    """评估（仅像素级指标，去除行长相关计算以加速验证）

    说明：
      - 保留原函数签名中的 gt_cache / pred_len_smooth_window 以兼容旧调用，但不会再使用。
      - 输出指标仅包含：precision / recall / f1 / accuracy / iou / dice / val_loss
      - prediction_masks 仍然返回，便于你按 best 保存预测 PNG。
    """
    model.eval()

    masks = []
    preds = []
    running_loss = []
    prediction_masks = []

    with torch.no_grad():
        for batch in tqdm.tqdm(loader, 'Validation'):
            img = batch['bands'].to(device)
            mask = batch['mask'].to(device)
            names = batch['name']

            pred_logits = model(img)
            loss_torch = criterion(pred_logits, mask)

            # logits -> binary prediction (no smoothing by default)
            bin_pred_mask = logit2label(pred_logits.detach(), thres=0.5, smooth_sigma=0)

            gt_np = mask.detach().cpu().numpy().astype(np.uint8)
            if gt_np.ndim == 4:
                gt_np = gt_np[:, 0]
            gt_np = (gt_np > 0).astype(np.uint8)

            pr_np = bin_pred_mask.astype(np.uint8)
            if pr_np.ndim == 4:
                pr_np = pr_np[:, 0]
            pr_np = (pr_np > 0).astype(np.uint8)

            # store per-batch masks for optional saving (use first name if list)
            if isinstance(names, (list, tuple)):
                nm0 = names[0]
            else:
                nm0 = names
            prediction_masks.append({'mask': pr_np, 'name': nm0})

            running_loss.append(float(loss_torch.detach().item()))
            if torch.isnan(loss_torch):
                print("[WARN] WARNING NAN")

            masks.append(gt_np.flatten())
            preds.append(pr_np.flatten())

    # ========== pixel-level ==========
    Y = np.concatenate(masks, axis=None).astype(np.uint8) if masks else np.array([], dtype=np.uint8)
    PREDS = np.concatenate(preds, axis=None).astype(np.uint8) if preds else np.array([], dtype=np.uint8)

    scores = evaluation(Y, PREDS) if Y.size else {
        'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'accuracy': 0.0, 'iou': 0.0, 'dice': 0.0
    }

    val_loss = float(np.array(running_loss).mean()) if running_loss else 0.0
    scores['val_loss'] = val_loss

    # ========== TensorBoard ==========
    # Use last batch tensors if available
    try:
        tb_frame = build_tb_frame(img, mask, pr_np)
        writer.add_image(tb_frame, epoch, 'val')
    except Exception:
        pass

    writer.add_f1(scores['f1'], epoch, 'val')
    writer.add_loss(val_loss, epoch, 'val')

    writer._add_scalar('val/iou', scores['iou'], epoch, mode='val')
    writer._add_scalar('val/precision', scores['precision'], epoch, mode='val')
    writer._add_scalar('val/recall', scores['recall'], epoch, mode='val')
    writer._add_scalar('val/dice', scores['dice'], epoch, mode='val')
    writer._add_scalar('val/accuracy', scores['accuracy'], epoch, mode='val')

    dataset_name = '_'.join(loader.dataset.plot) if hasattr(loader, "dataset") and hasattr(loader.dataset, "plot") else "valset"

    print(
        f"[INF|Val] Mean Loss {val_loss:.4f} | "
        f"F1 {scores['f1']:.4f} | IoU {scores['iou']:.4f} | "
        f"P {scores['precision']:.4f} | R {scores['recall']:.4f} | "
        f"Dice {scores['dice']:.4f} | Acc {scores['accuracy']:.4f}"
    )

    return {
        'f1': scores['f1'],
        'iou': scores['iou'],
        'precision': scores['precision'],
        'recall': scores['recall'],
        'dice': scores['dice'],
        'accuracy': scores['accuracy'],
        'val_loss': val_loss,
    }, prediction_masks, dataset_name
