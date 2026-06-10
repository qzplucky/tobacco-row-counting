import json
import numpy as np
from PIL import Image
import cv2
import os
from glob import glob

# ============================================================
# 说明：
# - 原脚本输出的是彩色 10px 宽度 mask（适合可视化/评估）
# - 为了“行不断裂”的训练，更推荐输出 2px 中心线 line mask
#   然后在 Dataset 里由 line mask 计算 soft/hard（软带状/10px硬带）
#
# 推荐用法：
#   batch_convert_json_to_line_mask(input_dir, output_dir, thickness=2)
#   生成的 PNG 为单通道 0/255，文件名与图片保持一致（才能和 DataLoader 匹配）
# ============================================================

def create_color_mask(json_path, output_path, color_map=None, thickness=10):
    """将单个LabelMe标注的JSON文件转换为带颜色映射的彩色mask（主要用于可视化）"""
    default_color_map = {
        "background": [0, 0, 0],
        "row": [255, 255, 255],  # 建议白色，方便二值化
    }
    color_map = color_map if color_map is not None else default_color_map

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    height = data["imageHeight"]
    width = data["imageWidth"]
    gray_mask = np.zeros((height, width), dtype=np.uint8)

    for shape in data.get("shapes", []):
        if shape.get("label", "") != "row":
            continue
        points = np.array(shape["points"], dtype=np.int32)
        cv2.polylines(gray_mask, [points], isClosed=False, color=1, thickness=thickness)

    color_mask = np.zeros((height, width, 3), dtype=np.uint8)
    color_mask[gray_mask == 0] = color_map["background"]
    color_mask[gray_mask == 1] = color_map["row"]

    Image.fromarray(color_mask).save(output_path)
    return True


def create_line_mask(json_path, output_path, thickness=2):
    """输出单通道中心线 mask（0/255），用于训练结构连续性"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    height = data["imageHeight"]
    width = data["imageWidth"]
    line_mask = np.zeros((height, width), dtype=np.uint8)

    for shape in data.get("shapes", []):
        if shape.get("label", "") != "row":
            continue
        points = np.array(shape["points"], dtype=np.int32)
        cv2.polylines(line_mask, [points], isClosed=False, color=255, thickness=thickness)

    Image.fromarray(line_mask).save(output_path)
    return True


def batch_convert_json_to_mask(input_dir, output_dir, color_map=None, thickness=15):
    """批量输出彩色(10px) mask（可视化用）"""
    os.makedirs(output_dir, exist_ok=True)
    json_files = glob(os.path.join(input_dir, "*.json"))
    for json_file in json_files:
        file_name = os.path.splitext(os.path.basename(json_file))[0]
        output_file = os.path.join(output_dir, f"{file_name}.png")
        create_color_mask(json_file, output_file, color_map=color_map, thickness=thickness)


def batch_convert_json_to_line_mask(input_dir, output_dir, thickness=15):
    """批量输出 line mask（训练用）"""
    os.makedirs(output_dir, exist_ok=True)
    json_files = glob(os.path.join(input_dir, "*.json"))
    for json_file in json_files:
        file_name = os.path.splitext(os.path.basename(json_file))[0]
        output_file = os.path.join(output_dir, f"{file_name}.png")
        create_line_mask(json_file, output_file, thickness=thickness)


if __name__ == "__main__":
    input_directory = r"C:\Users\GIV\Data\pinjie\714-50"
    output_directory = r"C:\Users\GIV\Data\pinjie\714-50"

    # 1) 训练用：中心线 mask（推荐 thickness=2）
    batch_convert_json_to_line_mask(input_directory, output_directory, thickness=15)

    # 2) 可视化用：10px 彩色 mask（保留原功能）
    custom_color_map = {
        "background": [0, 0, 0],
        "row": [255, 255, 255]
    }
    #batch_convert_json_to_mask(input_directory, output_directory, color_map=custom_color_map, thickness=15)
