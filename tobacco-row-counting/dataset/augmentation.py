'''
Original implementation:  https://github.com/pytorch/vision/blob/main/references/segmentation/transforms.py
https://medium.com/mlearning-ai/understanding-torchvision-functionalities-for-pytorch-part-2-transforms-886b60d5c23a
'''

# 导入随机数生成模块，用于随机选择数据增强操作
import random
# 导入NumPy库，用于处理多维数组和矩阵
import numpy as np
# 导入PyTorch库，深度学习框架
import torch
# 从torchvision中导入transforms模块，用于图像变换操作
from torchvision import transforms as T
# 从torchvision的transforms模块中导入functional子模块，提供常用的图像变换函数
from torchvision.transforms import functional as F
import os

# 禁用 Albumentations 的版本检查（避免网络请求超时警告）
os.environ["ALBUMENTATIONS_NO_VERSION_CHECK"] = "1"

# 导入albumentations库，用于高效的图像数据增强
import albumentations as A
# 导入OpenCV库，用于计算机视觉任务
import cv2

# 定义最大旋转角度常量
MAX_ANGLE = 180

# 定义一个用于RGB图像数据增强的类
class augment_rgb():
    # 定义类属性，用于分割索引，初始值为0
    split_idx = 0
    # 参考链接，用于记录图像增强相关的资料
    # https://datamahadev.com/performing-image-augmentation-using-pytorch/
    # https://medium.com/pytorch/multi-target-in-albumentations-16a777e9006e

    # 类的构造函数，初始化数据增强的参数
    def __init__(self, max_angle = MAX_ANGLE):
        # 将传入的最大旋转角度赋值给类的实例属性
        self.max_angle = max_angle

        # 定义数据增强的组合变换
        self.transform = A.Compose([
            # 以0.5的概率进行水平翻转
            A.HorizontalFlip(p=0.5),
            A.CLAHE (clip_limit=4.0, tile_grid_size=(8, 8),  p=0.5),
            # 以0.5的概率进行颜色抖动，调整亮度、对比度、饱和度和色调
            A.ColorJitter (brightness=0.5, contrast=1, saturation=1, hue=0.1,  p=0.5),
            # 以0.5的概率进行平移、缩放和旋转操作，边界填充方式为常数填充
            A.Affine(
                border_mode=cv2.BORDER_CONSTANT,
                interpolation=cv2.INTER_LINEAR,  # image
                mask_interpolation=cv2.INTER_NEAREST,  # mask（关键）
                scale=(0.8, 1.2),
                rotate=(0, max_angle),
                translate_percent=(0.1, 0.1),
                p=0.5
            )
        ], 
        # 组合变换总是被应用
        p=1
        )

    # 定义类的可调用方法，当类的实例被调用时执行此方法
    def __call__(self, bands, mask, ago_indices):
        # 对输入的图像（bands）和掩码（mask）应用定义好的数据增强组合变换
        transformed = self.transform(image = bands,mask = mask)
        # 从变换结果中获取增强后的图像
        images = transformed['image']
        # 从变换结果中获取增强后的掩码
        masks = transformed['mask']
        # 返回增强后的图像、掩码和空列表
        return(images,masks,[])