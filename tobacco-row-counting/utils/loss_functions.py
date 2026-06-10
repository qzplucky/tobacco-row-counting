'''
损失函数模块，包含多种分割任务常用的损失函数

Author: Tiago Barros
Project: GreenAi
year: 2021
Modified: 2026-01-11
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import cv2

from typing import Any, Callable, Dict, Optional

# Optional: skeletonization backend (skimage preferred)
try:
    from skimage.morphology import skeletonize as _sk_skeletonize
except Exception:
    _sk_skeletonize = None


def dice_loss_with_logits(logits, targets, eps=1e-7):
    """
    Dice损失函数，用于分割任务

    Args:
        logits: (B, 1, H, W) - 模型输出的logits
        targets: (B, 1, H, W) 或 (B, H, W) - 真实掩码
        eps: 防止除零的小值

    Returns:
        1 - dice系数，作为损失值
    """
    probs = torch.sigmoid(logits)
    if targets.dim() == 3:
        targets = targets.unsqueeze(1)

    probs = probs.view(probs.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


# =========================
# clDice loss (soft skeleton)
# =========================

def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    """Soft erosion via min-pooling (approximated with max_pool on negative)."""
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)

def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    """Soft dilation via max pooling."""
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)

def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))

def _soft_skel(img: torch.Tensor, iters: int = 10) -> torch.Tensor:
    """Soft skeletonization for clDice. img in [0,1], shape (B,1,H,W)."""
    img = img.clamp(0, 1)
    skel = torch.zeros_like(img)
    for _ in range(int(iters)):
        opened = _soft_open(img)
        delta = (img - opened).clamp(min=0)
        skel = skel + delta * (1 - skel)
        img = _soft_erode(img)
    return skel.clamp(0, 1)

def cldice_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    skel_iters: int = 10,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    clDice loss for thin/filamentary structures.

    Args:
        logits: (B,1,H,W) raw logits
        targets: (B,1,H,W) or (B,H,W) binary mask
        skel_iters: iterations for soft skeletonization
        eps: numerical epsilon

    Returns:
        scalar loss = 1 - clDice
    """
    if targets.dim() == 3:
        targets = targets.unsqueeze(1)
    targets = targets.float()

    probs = torch.sigmoid(logits)

    skel_pred = _soft_skel(probs, iters=skel_iters)
    skel_gt = _soft_skel(targets, iters=skel_iters)

    tprec = (skel_pred * targets).sum(dim=(1, 2, 3)) / (skel_pred.sum(dim=(1, 2, 3)) + eps)
    tsens = (skel_gt * probs).sum(dim=(1, 2, 3)) / (skel_gt.sum(dim=(1, 2, 3)) + eps)

    cldice = (2 * tprec * tsens) / (tprec + tsens + eps)
    return 1.0 - cldice.mean()



# =========================
# End-zone loss components
# =========================

def _skeletonize_u8(mask_u8: np.ndarray) -> np.ndarray:
    """Skeletonize binary mask (H,W) uint8 {0,1}. Returns uint8 {0,1}."""
    if mask_u8.sum() == 0:
        return np.zeros_like(mask_u8, dtype=np.uint8)

    # Prefer skimage if available
    if _sk_skeletonize is not None:
        return _sk_skeletonize(mask_u8.astype(bool)).astype(np.uint8)

    # Fallback: OpenCV thinning if opencv-contrib is installed
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        sk = cv2.ximgproc.thinning((mask_u8 * 255).astype(np.uint8))
        return (sk > 0).astype(np.uint8)

    raise ImportError(
        "Skeletonization backend not available. Install scikit-image (pip install scikit-image) "
        "or opencv-contrib-python (for cv2.ximgproc.thinning)."
    )


def _walk_inward_point(skel: np.ndarray, y: int, x: int, steps: int = 10):
    """
    从端点(y,x)沿骨架向内走 steps 步，返回内侧点坐标。
    若中途断了，就返回最后一个可走点。
    """
    H, W = skel.shape
    nbh = [(-1, -1), (-1, 0), (-1, 1),
           (0, -1), (0, 1),
           (1, -1), (1, 0), (1, 1)]

    # 端点的第一步：找唯一骨架邻居
    prev = (y, x)
    curr = None
    for dy, dx in nbh:
        yy, xx = y + dy, x + dx
        if 0 <= yy < H and 0 <= xx < W and skel[yy, xx] == 1:
            curr = (yy, xx)
            break
    if curr is None:
        return (y, x)

    for _ in range(steps - 1):
        cy, cx = curr

        # 下一步：找骨架邻居，排除 prev
        nxt = None
        for dy, dx in nbh:
            yy, xx = cy + dy, cx + dx
            if 0 <= yy < H and 0 <= xx < W and skel[yy, xx] == 1 and (yy, xx) != prev:
                nxt = (yy, xx)
                break
        if nxt is None:
            break
        prev, curr = curr, nxt

    return curr


def build_endpoint_neg_zone(
        gt_mask: torch.Tensor,
        width: int = 15,
        ignore_border: int = 24,
        walk_steps: int = 12,
        min_gap: int = 10,
        max_gap: int = 80,
        angle_deg: float = 35.0,
        perp_tol: int = 30,  # 垂直偏移阈值（像素）
        dist_penalty: float = 0.01  # 距离惩罚系数（score里用）
) -> torch.Tensor:
    """
    端点配对(gap pairing)生成“单个gap end_zone”，避免一个gap出现两个end_zone，并提高方向稳定性。
    加入 perp_tol 约束，防止跨行误配。
    """
    assert gt_mask.ndim == 4 and gt_mask.shape[1] == 1, "gt_mask should be (B,1,H,W)"
    device = gt_mask.device
    gt = (gt_mask.detach().cpu().numpy() > 0.5).astype(np.uint8)

    B, _, H, W = gt.shape
    zones = np.zeros_like(gt, dtype=np.uint8)

    nbh = [(-1, -1), (-1, 0), (-1, 1),
           (0, -1), (0, 1),
           (1, -1), (1, 0), (1, 1)]

    cos_thr = np.cos(np.deg2rad(angle_deg))

    for b in range(B):
        m = gt[b, 0]  # (H,W)
        skel = _skeletonize_u8(m)
        if skel.sum() == 0:
            continue

        # 计算端点：骨架点且8邻域骨架邻居数==1
        ys, xs = np.where(skel == 1)
        endpoints = []
        for y, x in zip(ys, xs):
            cnt = 0
            for dy, dx in nbh:
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and skel[yy, xx] == 1:
                    cnt += 1
            if cnt == 1:
                # ignore border
                if (y < ignore_border or y >= H - ignore_border or x < ignore_border or x >= W - ignore_border):
                    continue
                endpoints.append((int(y), int(x)))

        if len(endpoints) == 0:
            continue

        # 为每个端点估计稳定外向方向向量 o_i（单位向量）
        dirs = []
        for (y, x) in endpoints:
            iy, ix = _walk_inward_point(skel, y, x, steps=walk_steps)
            vy = y - iy
            vx = x - ix
            norm = (vy * vy + vx * vx) ** 0.5 + 1e-6
            dirs.append((vy / norm, vx / norm))  # outward

        N = len(endpoints)

        # 对每个端点 i，寻找最优 j
        best_for_i = [-1] * N
        best_score_for_i = [-1e9] * N

        for i in range(N):
            yi, xi = endpoints[i]
            oy, ox = dirs[i]

            best_j = -1
            best_score = -1e9

            # outward_i 的法向量 n = (-ox, oy)，用于垂直偏移约束
            ny = -ox
            nx = oy

            for j in range(N):
                if j == i:
                    continue

                yj, xj = endpoints[j]

                dy = yj - yi
                dx = xj - xi
                dist = (dy * dy + dx * dx) ** 0.5
                if dist < min_gap or dist > max_gap:
                    continue

                # 垂直偏移约束：abs(dot(v, n)) <= perp_tol
                perp = abs(dy * ny + dx * nx)
                if perp > perp_tol:
                    continue

                # 单位连接向量 u = v / dist
                uy = dy / (dist + 1e-6)
                ux = dx / (dist + 1e-6)

                # 端点 i 的 outward 与 u 同向
                cos_i = oy * uy + ox * ux
                if cos_i < cos_thr:
                    continue

                # 端点 j 的 outward 与 (-u) 同向
                oyj, oxj = dirs[j]
                cos_j = oyj * (-uy) + oxj * (-ux)
                if cos_j < cos_thr:
                    continue

                # score：方向一致性 - 距离惩罚
                score = (cos_i + cos_j) - dist_penalty * dist
                if score > best_score:
                    best_score = score
                    best_j = j

            if best_j >= 0:
                best_for_i[i] = best_j
                best_score_for_i[i] = best_score

        # 互选配对：i->j 且 j->i
        paired = set()
        for i in range(N):
            j = best_for_i[i]
            if j < 0:
                continue
            if best_for_i[j] == i:
                a, b2 = (i, j) if i < j else (j, i)
                paired.add((a, b2))

        # 画 end_zone：每对匹配端点画一条粗线
        zone = np.zeros((H, W), dtype=np.uint8)
        for (i, j) in paired:
            yi, xi = endpoints[i]
            yj, xj = endpoints[j]
            cv2.line(zone, (xi, yi), (xj, yj), color=1, thickness=width)

        # 只惩罚背景
        zone = (zone > 0).astype(np.uint8)
        zone = zone & (m == 0).astype(np.uint8)

        zones[b, 0] = zone

    return torch.from_numpy(zones).float().to(device)


def endpoint_neg_loss(logits: torch.Tensor, end_zone: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    在 end_zone 区域对“预测为1”进行惩罚（target=0 的 BCEWithLogits），并按 end_zone 覆盖像素数归一。
    """
    per_pixel = F.binary_cross_entropy_with_logits(
        logits, torch.zeros_like(logits), reduction='none'
    )
    weighted = per_pixel * end_zone
    denom = end_zone.sum().clamp_min(eps)
    return weighted.sum() / denom


class EndZoneCompositeLoss(nn.Module):
    """
    复合损失：L = L_seg + end_lambda * L_end

    - L_seg: 由 base_criterion 计算（BCE/Dice/Hybrid 等）
    - L_end: endpoint_neg_loss(logits, build_endpoint_neg_zone(targets))
    """

    def __init__(
            self,
            base_criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
            end_lambda: float = 8.0,
            end_cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.base_criterion = base_criterion
        self.end_lambda = float(end_lambda)
        self.end_cfg: Dict[str, Any] = dict(end_cfg or {})

        # 可选：用于外部记录分量（不参与反传）
        self.last_seg: Optional[torch.Tensor] = None
        self.last_end: Optional[torch.Tensor] = None
        self.last_total: Optional[torch.Tensor] = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # 兼容 targets=(B,H,W)
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)

        seg = self.base_criterion(logits, targets)

        end_zone = build_endpoint_neg_zone(targets, **self.end_cfg)
        end = endpoint_neg_loss(logits, end_zone)

        total = seg + self.end_lambda * end

        self.last_seg = seg.detach()
        self.last_end = end.detach()
        self.last_total = total.detach()

        return total


# =========================
# Loss factory
# =========================

def _build_base_criterion(loss_config: Dict[str, Any], device: torch.device):
    """构造基础分割损失（不含 end_zone 部分）。"""
    loss_type = loss_config['type']

    if loss_type == 'bce':
        return nn.BCEWithLogitsLoss()

    if loss_type == 'bce_weighted':
        pos_weight = torch.tensor([loss_config['pos_weight']], device=device)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if loss_type == 'dice':
        return dice_loss_with_logits

    if loss_type == 'cldice':
        skel_iters = int(loss_config.get('cldice_iters', 10))

        def _cl(logits, targets):
            return cldice_loss_with_logits(logits, targets, skel_iters=skel_iters)

        return _cl

    if loss_type == 'hybrid':
        pos_weight = torch.tensor([loss_config['pos_weight']], device=device)
        bce_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        lambda_dice = float(loss_config.get('lambda_dice', 1.0))
        lambda_bce = float(loss_config.get('lambda_bce', 1.0))

        def hybrid_loss(logits, targets):
            bce_loss = bce_criterion(logits, targets)
            dice = dice_loss_with_logits(logits, targets)
            return lambda_bce * bce_loss + lambda_dice * dice

        return hybrid_loss

    if loss_type == 'hybrid_cldice':
        pos_weight = torch.tensor([loss_config['pos_weight']], device=device)
        bce_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        lambda_bce = float(loss_config.get('lambda_bce', 1.0))
        lambda_dice = float(loss_config.get('lambda_dice', 0.5))
        lambda_cldice = float(loss_config.get('lambda_cldice', 0.3))
        skel_iters = int(loss_config.get('cldice_iters', 10))

        def hybrid_cldice_loss(logits, targets):
            bce_loss = bce_criterion(logits, targets)
            dice = dice_loss_with_logits(logits, targets)
            cl = cldice_loss_with_logits(logits, targets, skel_iters=skel_iters)
            return lambda_bce * bce_loss + lambda_dice * dice + lambda_cldice * cl

        return hybrid_cldice_loss

    raise ValueError(f"Unsupported loss type: {loss_type}")


def get_loss_function(loss_config: Dict[str, Any], device: torch.device):
    """
    获取损失函数

    Args:
        loss_config: 损失函数配置字典
        device: 计算设备

    Returns:
        损失函数（callable 或 nn.Module）

    支持的损失函数类型：
        - bce: 普通BCE损失
        - bce_weighted: 带权重的BCE损失
        - dice: Dice损失
        - hybrid: 混合损失（BCE + Dice）
        - cldice: clDice 损失（细长结构拓扑约束）
        - hybrid_cldice: 混合损失（BCE + Dice + clDice）
        - endzone: 复合损失（base + end_loss），用于抑制跨缺苗处错误连接
    """
    default_config: Dict[str, Any] = {
        'type': 'bce_weighted',
        'pos_weight': 5.0,
        'lambda_dice': 1.0,
        'lambda_bce': 1.0,
        'lambda_cldice': 0.3,
        'cldice_iters': 10,

        # endzone 扩展字段（仅当 type=endzone 生效）
        'base_type': 'bce_weighted',  # 底层分割损失类型
        'end_lambda': 8.0,  # end_loss 权重
        'end_cfg': {  # build_endpoint_neg_zone 的参数
            'width': 15,
            'ignore_border': 24,
            'walk_steps': 12,
            'min_gap': 10,
            'max_gap': 80,
            'angle_deg': 35.0,
            'perp_tol': 30,
            'dist_penalty': 0.01,
        },
    }

    if loss_config is None:
        loss_config = {}

    # 更新配置
    merged: Dict[str, Any] = {**default_config, **loss_config}
    loss_type = merged['type']

    # 1) 原有基础损失：保持兼容
    if loss_type in ('bce', 'bce_weighted', 'dice', 'cldice', 'hybrid', 'hybrid_cldice'):
        return _build_base_criterion(merged, device)

    # 2) endzone 复合损失：统一 train / val 的损失口径
    if loss_type == 'endzone':
        base_type = merged.get('base_type', 'bce_weighted')

        base_cfg = dict(merged)
        base_cfg['type'] = base_type

        base_criterion = _build_base_criterion(base_cfg, device)

        return EndZoneCompositeLoss(
            base_criterion=base_criterion,
            end_lambda=float(merged.get('end_lambda', 8.0)),
            end_cfg=merged.get('end_cfg', {}),
        )

    raise ValueError(f"Unsupported loss type: {loss_type}")
