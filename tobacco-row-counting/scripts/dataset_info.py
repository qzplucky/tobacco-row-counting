
"""
此文件主要用于从指定数据集中获取数据，并统计数据集中像素的相关信息，
包含生成批次数据、获取数据集数据以及统计像素信息等功能。
"""

# 导入参数解析模块，用于解析命令行参数
import argparse
# 从 torch.utils 导入 tensorboard 模块，用于可视化训练过程
from torch.utils import tensorboard
# 导入 NumPy 库，用于数值计算和数组操作
import numpy as np
# 从 PIL 库导入 Image 模块，用于图像处理
from PIL import Image
# 导入 PyTorch 库，用于深度学习相关操作
import torch
# 导入 torchvision 库，提供计算机视觉任务的工具和数据集
import torchvision
# 从 torchvision 导入 transforms 模块，用于图像变换
from torchvision import transforms
# 导入操作系统相关功能的模块，用于文件和目录操作
import os 
# 导入路径处理模块，用于处理文件和目录路径
import pathlib
# 导入系统相关功能的模块，用于操作 Python 解释器
import sys
# 从 tqdm 库导入 tqdm 类，用于显示进度条
from tqdm import tqdm
# 从 torch.utils.data 导入 Dataset 和 DataLoader 类，用于构建数据集和数据加载器
from torch.utils.data import Dataset, DataLoader 

# 获取当前文件所在目录的父目录的绝对路径的上一级目录路径
package_root  = os.path.dirname(pathlib.Path(__file__).parent.absolute())
# 将该路径添加到 Python 模块搜索路径中
sys.path.append(package_root)

# 从 dataset.learning_dataset 模块导入 dataset_wrapper 类，用于包装数据集
from dataset.learning_dataset import dataset_wrapper
# 从 dataset 模块导入 augmentation 模块，用于数据增强
from dataset import augmentation

# 定义图像高度常量
HEIGHT = 1024
# 定义图像宽度常量
WIDTH = 1024
# 定义批次大小常量
BATCH_SIZE = 2
# 定义最大训练轮数常量
MAX_EPOCH = 20

def generate_batches(tensorlist, batch_size):
    """
    将输入的张量列表按指定批次大小划分为多个批次。

    :param tensorlist: 输入的张量列表
    :param batch_size: 每个批次的大小
    :return: 划分好的批次列表
    """
    # 将输入的张量列表转换为 NumPy 数组
    tensorlist_np = np.array(tensorlist)
    # 获取张量列表的长度
    length = len(tensorlist)
    # 计算需要划分的步数
    steps = int(length / batch_size) + 1
    # 生成每个批次的上界索引数组
    upper_idx = np.array(range(batch_size, length, batch_size))
    # 生成每个批次的下界索引数组
    lower_idx = np.array(range(0, length, batch_size))
    # 如果最后一个上界索引不等于列表长度，将列表长度添加到上界索引数组中
    if upper_idx[-1] != length:
        upper_idx = np.append(upper_idx, length)
    
    # 初始化批次列表
    batch_list = []
    # 遍历每个批次的下界和上界索引
    for l, u in zip(lower_idx, upper_idx):
        if tensorlist.dtype == '<U11':
            # 如果张量列表的数据类型为字符串，直接按索引切片
            batch = tensorlist[l:u]
        else:
            # 否则，按索引切片并保留完整的维度
            batch = tensorlist[l:u, :, :, :]
        # 将划分好的批次添加到批次列表中
        batch_list.append(batch)
    
    return batch_list

def get_data_from_dataset(dataset):
    """
    从数据集中获取图像、掩码、预测结果和文件名数据。

    :param dataset: 输入的数据集
    :return: 包含图像、掩码、预测结果和文件名的字典
    """
    # 初始化图像向量列表
    image_vector = []
    # 初始化掩码向量列表
    mask_vector  = []
    # 初始化预测结果向量列表
    pred_vector = []
    # 初始化文件名向量列表
    names_vector = []

    # 遍历数据集中的每个样本，并显示进度条
    for sample in tqdm(dataset):
        # 将样本中的波段数据添加到图像向量列表中
        image_vector.extend(sample['bands'])
        # 将样本中的掩码数据添加到掩码向量列表中
        mask_vector.extend(sample['mask'])
        # 生成随机预测结果并添加到预测结果向量列表中
        pred_vector.extend(torch.rand(BATCH_SIZE, 1, HEIGHT, WIDTH))
        # 将样本中的文件名添加到文件名向量列表中
        names_vector.extend(sample['name']) 

    # 将图像向量列表堆叠成一个张量
    image_vector = torch.stack(image_vector, axis=0)
    # 将掩码向量列表堆叠成一个张量
    mask_vector = torch.stack(mask_vector, axis=0)
    # 将预测结果向量列表堆叠成一个张量
    pred_vector = torch.stack(pred_vector, axis=0)
    # 将文件名向量列表转换为 NumPy 数组
    names_vector = np.array(names_vector)
    
    return {'imgs': image_vector, 'masks': mask_vector, 'preds': pred_vector, 'name': names_vector}

def pixel_info(dataset_loader) -> bool:
    """
    统计数据集中掩码像素的正、负样本数量以及相关比例。

    :param dataset_loader: 输入的数据集加载器
    :return: 布尔类型，函数逻辑上无实际返回用途，仅标注返回类型
    """
    # 此处代码存在错误，本应使用 dataset_loader 但却使用了未定义的 dataset
    # 正确做法应该是先遍历 dataset_loader 再获取数据
    # 下面先假设修正为使用 dataset_loader 中的数据
    # 先将数据加载器中的数据取出
    # 注意：实际使用时需要根据 dataset_loader 的结构调整，这里简化处理
    # 这里为了修正代码逻辑，重新获取数据
    data = []
    for batch in dataset_loader:
        data.extend(batch)
    
    # 获取数据
    images = get_data_from_dataset(data)

    # 从返回的字典中获取图像数据
    imgs = images['imgs']
    # 从返回的字典中获取掩码数据
    masks = images['masks']
    # 从返回的字典中获取预测结果数据
    pred = images['preds']
    # 从返回的字典中获取文件名数据
    names = images['name']

    # 初始化正样本像素数量
    pos = 0
    # 初始化负样本像素数量
    neg = 0
    # 初始化总像素数量
    total = 0
    # 遍历图像、掩码、预测结果和文件名数据，并显示进度条
    for e, (i, m, p, n) in tqdm(enumerate(zip(imgs, masks, pred, names))):
        # 将掩码张量转换为 NumPy 数组
        m = m.numpy()
        # 计算正样本像素数量
        pos_pixels = 1 * (m == 1).sum()
        # 计算负样本像素数量
        neg_pixels = 1 * (m == 0).sum()
        # 计算总像素数量
        tot_pixels = len(m.flatten())
        # 累加总像素数量
        total = total + tot_pixels
        # 累加正样本像素数量
        pos = pos + pos_pixels
        # 累加负样本像素数量
        neg = neg + neg_pixels

    # 打印正样本像素数量
    print("positive: %d" % (pos))
    # 打印负样本像素数量
    print("negative: %d" % (neg))
    # 此处存在错误，本应打印总像素数量却写成了 "negative"
    print("total: %d" % (total))

    # 打印正样本像素比例
    print("positive: %f" % (pos / total))
    # 打印负样本像素比例
    print("Negative: %f" % (neg / total))
    # 打印正、负样本像素数量的比例
    print("Ratio: %f" % (pos / neg))

    # 获取掩码的帧数
    n_frames = masks.numpy().shape[0]
    # 打印帧数
    print("Frames: %d" % (n_frames))

if __name__ == '__main__':
    # 定义数据集列表，指定使用的数据集名称
    DATASET = ['data1']
    # 注释掉的代码，原本也是指定数据集名称
    # DATASET = ['qtabaixo']

    # 定义数据集根目录路径
    root = r'C:\\Users\GIV\Project\winproject\DL_vineyard_segmentation_study-main\DL_vineyard_segmentation_study-main\dataset\learning'
    # 定义传感器类型
    sensor = 'x7'
  
    # 定义需要使用的波段字典
    bands = {'R': True, 'G': True, 'B': True}
    # 注释掉的代码，原本定义需要使用的波段
    #bands = {'NIR': True}
    # 定义随机字符串，具体用途未在当前代码中体现
    RANDOM = "SHOW_data_NEW_13_norm"

    # 生成数据集名称
    name = ''.join(['_'.join(DATASET), 's', sensor, 'h', str(HEIGHT), 'w', str(WIDTH), 'b', str(BATCH_SIZE), 'e', str(MAX_EPOCH), '_'.join(bands.keys())])
    
    # 注释掉的代码，原本可能用于测试 TensorBoard 写入器
    #test_tf_writer_on_synthetic_data(writer,images,signals,'train')
    #test_tf_writer_on_synthetic_data(writer,images,signals,'val')

    # 注释掉的代码，原本定义数据集根目录路径
    #root = '/home/tiago/desktop_home/workspace/dataset/learning'

    # 定义是否进行数据增强的标志
    augment = False
    # 注释掉的代码，原本用于初始化数据增强操作
    #aug = augmentation(sensor_type = sensor)
    # 初始化数据增强对象为 None
    aug = None

    # 初始化数据集包装器
    dataset = dataset_wrapper(
        root,
        DATASET,
        sensor,
        bands, 
        agro_index={'NDVI': False}, 
        transform=aug, 
        path_type='global',
        fraction=1
    )
    
    # 初始化数据加载器
    dataset_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    # 调用 pixel_info 函数统计像素信息
    pixel_info(dataset_loader)
