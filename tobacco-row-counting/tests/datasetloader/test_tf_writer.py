
"""
此模块的主要功能是测试 `tf_writer` 工具，通过生成合成数据和从自定义数据集中获取数据，
调用 `tf_writer` 的相关方法将数据写入 TensorBoard 进行可视化展示。
"""

# 导入 argparse 模块，用于解析命令行参数
import argparse
# 从 torch.utils 导入 tensorboard，用于与 TensorBoard 交互
from torch.utils import tensorboard
# 导入 numpy 库，用于数值计算和数组操作
import numpy as np
# 从 PIL 导入 Image 模块，用于图像处理
from PIL import Image
# 导入 torch 库，PyTorch 深度学习框架
import torch
# 导入 torchvision 库，用于计算机视觉任务
import torchvision
# 从 torchvision 导入 transforms 模块，用于图像变换
from torchvision import transforms
# 导入 os 模块，用于操作系统相关操作，如文件路径处理
import os 
# 导入 pathlib 模块，用于跨平台的路径操作
import pathlib
# 导入 sys 模块，用于与 Python 解释器交互，如修改模块搜索路径
import sys
# 从 tqdm 导入 tqdm 类，用于显示进度条
from tqdm import tqdm
# 从 torch.utils.data 导入 Dataset 和 DataLoader 类，用于数据集管理和数据加载
from torch.utils.data import Dataset, DataLoader 

# 获取当前文件所在目录的父目录的父目录的绝对路径
package_root  = os.path.dirname(pathlib.Path(__file__).parent.parent.absolute())
# 将该路径添加到 Python 模块搜索路径中，以便导入自定义模块
sys.path.append(package_root)

# 从 utils 模块导入 tf_writer 子模块
from utils import tf_writer
# 从 dataset.learning_dataset 模块导入 dataset_wrapper 类
from dataset.learning_dataset import dataset_wrapper
# 从 dataset.augmentation 模块导入 augment_rgb 类，并将其重命名为 augmentation
from dataset.augmentation import augment_rgb as augmentation

# 定义图像的高度常量
HEIGHT = 240
# 定义图像的宽度常量
WIDTH = 240
# 定义批量大小常量
BATCH_SIZE = 5
# 定义最大训练轮数常量
MAX_EPOCH = 20

def generate_batches(tensorlist, batch_size):
    """
    将输入的张量列表按指定批量大小分割成多个批次。

    :param tensorlist: 输入的张量列表
    :param batch_size: 每个批次的大小
    :return: 分割后的批次列表
    """
    # 将张量列表转换为 numpy 数组
    tensorlist_np = np.array(tensorlist)
    # 获取张量列表的长度
    length = len(tensorlist)
    # 计算分割的步数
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
    # 遍历每个批次的上下界索引
    for l, u in zip(lower_idx, upper_idx):
        # 如果张量列表的数据类型为字符串类型
        if tensorlist.dtype == '<U11':
            # 按索引切片获取批次
            batch = tensorlist[l:u]
        else:
            # 对于非字符串类型，按索引切片并保持维度
            batch = tensorlist[l:u, :, :, :]
        # 将批次添加到批次列表中
        batch_list.append(batch)
    
    return batch_list

def image_generator(height, width, batch, n_batches):
    """
    生成随机的图像、掩码和预测结果张量。

    :param height: 图像的高度
    :param width: 图像的宽度
    :param batch: 每个批次的样本数量
    :param n_batches: 批次的数量
    :return: 生成的图像、掩码和预测结果张量
    """
    # 生成随机的图像张量
    image = torch.rand(n_batches, batch, 3, height, width)
    # 生成随机的掩码张量
    masks = torch.rand(n_batches, batch, 1, height, width)
    # 生成随机的预测结果张量
    pred = torch.rand(n_batches, batch, 1, height, width)

    return image, masks, pred

def signal_generator(samples):
    """
    生成随机信号和对应的 x 轴坐标张量。

    :param samples: 样本数量
    :return: 生成的随机信号和对应的 x 轴坐标张量
    """
    # 生成随机信号张量
    signal = torch.rand(samples)
    # 生成对应的 x 轴坐标张量
    x_axis = torch.tensor(range(samples))

    return signal, x_axis

def synthetic_data_generator():
    """
    生成合成数据，包括图像、掩码、预测结果和信号数据。

    :return: 包含图像数据和信号数据的字典
    """
    # 调用 image_generator 函数生成图像、掩码和预测结果
    images, masks, preds  = image_generator(HEIGHT, WIDTH, BATCH_SIZE, MAX_EPOCH)
    # 调用 signal_generator 函数生成 F1 分数信号和对应的轮数
    f1_signal, epoch     = signal_generator(MAX_EPOCH)
    # 调用 signal_generator 函数生成损失信号和对应的轮数
    loss_signal, epoch   = signal_generator(MAX_EPOCH)

    # 将图像、掩码和预测结果存储在一个字典中
    images = {'imgs': images, 'masks': masks, 'preds': preds}
    # 将 F1 分数信号、损失信号和轮数存储在一个字典中
    signals = {'f1': f1_signal, 'loss': loss_signal, 'epoch': epoch}

    return images, signals

def get_data_from_dataset(dataset):
    """
    从给定的数据集中获取图像、掩码、预测结果和样本名称。

    :param dataset: 输入的数据集
    :return: 包含图像、掩码、预测结果和样本名称的字典
    """
    # 初始化图像向量列表
    image_vector = []
    # 初始化掩码向量列表
    mask_vector  = []
    # 初始化预测结果向量列表
    pred_vector = []
    # 初始化样本名称向量列表
    names_vector = []

    # 遍历数据集中的每个样本，并显示进度条
    for sample in tqdm(dataset):
        # 将样本中的波段数据添加到图像向量列表中
        image_vector.extend(sample['bands'])
        # 将样本中的掩码数据添加到掩码向量列表中
        mask_vector.extend(sample['mask'])
        # 生成随机的预测结果并添加到预测结果向量列表中
        pred_vector.extend(torch.rand(BATCH_SIZE, 1, HEIGHT, WIDTH))
        # 将样本中的名称添加到样本名称向量列表中
        names_vector.extend(sample['name']) 

    # 将图像向量列表堆叠成一个张量
    image_vector = torch.stack(image_vector, axis=0)
    # 将掩码向量列表堆叠成一个张量
    mask_vector = torch.stack(mask_vector, axis=0)
    # 将预测结果向量列表堆叠成一个张量
    pred_vector = torch.stack(pred_vector, axis=0)
    # 将样本名称向量列表转换为 numpy 数组
    names_vector = np.array(names_vector)
    
    return {'imgs': image_vector, 'masks': mask_vector, 'preds': pred_vector, 'name': names_vector}

def test_tf_writer_on_dataset(writer, dataset, mode) -> bool:
    """
    使用真实数据集测试 tf_writer，将数据写入 TensorBoard。

    :param writer: TensorBoard 写入器对象
    :param dataset: 输入的数据集
    :param mode: 写入模式，如 'train'、'val'、'dataset'
    :return: 布尔值，当前函数未返回实际值，可根据需求添加返回逻辑
    """
    # 从数据集中获取图像、掩码、预测结果和样本名称
    images = get_data_from_dataset(dataset)

    # 从返回的字典中获取图像数据
    imgs = images['imgs']
    # 从返回的字典中获取掩码数据
    masks = images['masks']
    # 从返回的字典中获取预测结果数据
    pred = images['preds']
    # 从返回的字典中获取样本名称数据
    names = images['name']
    # 将图像数据按批量大小分割成多个批次
    imgs = generate_batches(imgs, 5)
    # 将掩码数据按批量大小分割成多个批次
    masks = generate_batches(masks, 5)
    # 将预测结果数据按批量大小分割成多个批次
    pred = generate_batches(pred, 5)
    # 将样本名称数据按批量大小分割成多个批次
    names = generate_batches(names, 5)

    # 遍历每个批次，并显示进度条
    for e, (i, m, p, n) in tqdm(enumerate(zip(imgs, masks, pred, names))):
        # 调用 tf_writer 的 build_tb_frame 方法构建 TensorBoard 显示的帧
        tb_frame = tf_writer.build_tb_frame(i, m, p)
        # 调用 writer 的 add_image 方法将帧写入 TensorBoard
        writer.add_image(tb_frame, e, mode)
        # 注释掉的代码，用于暂停程序，等待用户输入
        # input("Press Enter to continue...")

def test_tf_writer_on_synthetic_data(writer, images, signals, mode) -> bool:
    """
    使用合成数据测试 tf_writer，将数据写入 TensorBoard。

    :param writer: TensorBoard 写入器对象
    :param images: 包含图像、掩码和预测结果的字典
    :param signals: 包含 F1 分数信号、损失信号和轮数的字典
    :param mode: 写入模式，如 'train'、'val'、'dataset'
    :return: 布尔值，当前函数未返回实际值，可根据需求添加返回逻辑
    """
    # 从图像字典中获取图像数据
    imgs = images['imgs']
    # 从图像字典中获取掩码数据
    masks = images['masks']
    # 从图像字典中获取预测结果数据
    pred = images['preds']

    # 从信号字典中获取轮数数据
    epoch = signals['epoch']
    # 从信号字典中获取 F1 分数信号数据
    f1 = signals['f1']
    # 从信号字典中获取损失信号数据
    loss = signals['loss']

    # 遍历每个批次的图像、掩码、预测结果和轮数
    for i, m, p, e in zip(imgs, masks, pred, epoch):
        # 调用 tf_writer 的 build_tb_frame 方法构建 TensorBoard 显示的帧
        tb_frame = tf_writer.build_tb_frame(i, m, p)
        # 调用 writer 的 add_image 方法将帧写入 TensorBoard
        writer.add_image(tb_frame, e, mode)

    # 遍历每个轮数的损失信号、F1 分数信号和轮数
    for l, f, e in zip(loss, f1, epoch):
        # 调用 writer 的 add_f1 方法将 F1 分数信号写入 TensorBoard
        writer.add_f1(f, e, mode)
        # 调用 writer 的 add_loss 方法将损失信号写入 TensorBoard
        writer.add_loss(l, e, mode)

if __name__ == '__main__':
    # 定义数据集列表，先定义为包含三个元素，后更新为包含两个元素
    DATASET = ['qtabaixo', 'esac', 'valdoeiro']
    DATASET = ['esac', 'valdoeiro']

    # 定义数据集根目录
    root = '/home/tiago/learning'
    # 定义传感器类型
    sensor = 'altum'
  
    # 注释掉的波段配置，原本包含 RGB 波段
    # bands = {'R':True, 'G':True, 'B':True}
    # 定义当前使用的波段，仅包含近红外波段
    bands = {'NIR': True}
    # 定义随机显示标识
    RANDOM = "DISPLAY_NIR"

    # 构建保存文件的名称
    name = ''.join([
        '_'.join(DATASET),
        's', sensor,
        'h', str(HEIGHT),
        'w', str(WIDTH),
        'b', str(BATCH_SIZE),
        'e', str(MAX_EPOCH),
        '_'.join(bands.keys())
    ])
    
    # 初始化 TensorBoard 写入器
    writer = tf_writer.writer(
        os.path.join('saved', name + RANDOM),
        mode=['train', 'val', 'dataset']
    )

    # 注释掉的代码，原本用于使用合成数据测试 tf_writer
    # test_tf_writer_on_synthetic_data(writer, images, signals, 'train')
    # test_tf_writer_on_synthetic_data(writer, images, signals, 'val')

    # 注释掉的数据集根目录，可能用于其他测试
    # root = '/home/tiago/desktop_home/workspace/dataset/learning'

    # 定义是否进行数据增强的标志
    augment = False
    # 注释掉的代码，原本用于初始化数据增强对象
    # aug = augmentation(sensor_type = sensor)
    # 将数据增强对象设为 None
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
        fraction=0.1
    )
    
    # 初始化数据加载器
    dataset_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    # 使用真实数据集测试 tf_writer
    test_tf_writer_on_dataset(writer, dataset_loader, 'dataset')
