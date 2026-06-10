import os
from PIL import Image
import numpy as np
from tqdm import tqdm

# =============================
# 配置：你的 mask 目录路径
# =============================
MASK_DIR = r"C:\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning\mask629"

# 支持的 mask 文件格式
VALID_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')


def compute_pos_weight_from_masks(mask_dir):
    pos_pixels = 0
    neg_pixels = 0

    mask_files = [
        os.path.join(mask_dir, f)
        for f in os.listdir(mask_dir)
        if f.lower().endswith(VALID_EXTS)
    ]

    if len(mask_files) == 0:
        raise RuntimeError("在指定目录下没有找到 mask 文件")

    print(f"Found {len(mask_files)} mask files")

    for mask_path in tqdm(mask_files):
        # 以灰度方式读取 mask
        mask = Image.open(mask_path).convert('L')
        mask_np = np.array(mask)

        # 二值化（适配 0/255 或 0/1）
        mask_bin = (mask_np > 0).astype(np.uint8)

        pos_pixels += np.sum(mask_bin == 1)
        neg_pixels += np.sum(mask_bin == 0)

    total_pixels = pos_pixels + neg_pixels

    print("\n===== Pixel Statistics =====")
    print(f"Positive pixels : {pos_pixels}")
    print(f"Negative pixels : {neg_pixels}")
    print(f"Total pixels    : {total_pixels}")
    print(f"Positive ratio  : {pos_pixels / total_pixels:.6f}")
    print(f"Negative ratio  : {neg_pixels / total_pixels:.6f}")

    if pos_pixels == 0:
        raise RuntimeError("正样本像素数量为 0，无法计算 pos_weight")

    pos_weight = neg_pixels / pos_pixels

    print("\n===== BCEWithLogitsLoss =====")
    print(f"Recommended pos_weight = {pos_weight:.4f}")

    return pos_weight


if __name__ == '__main__':
    pos_weight = compute_pos_weight_from_masks(MASK_DIR)

    print("\n在 PyTorch 中使用方式示例：")
    print("--------------------------------")
    print("import torch")
    print("criterion = torch.nn.BCEWithLogitsLoss(")
    print("    pos_weight=torch.tensor([%.6f], device=device)" % pos_weight)
    print(")")
