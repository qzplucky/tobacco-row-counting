
# 导入 argparse 模块，用于解析命令行参数，但在当前文件中未实际使用
import argparse
# 从 torch.utils 导入 tensorboard 模块，用于记录训练过程中的数据，可用于可视化
from torch.utils import tensorboard
# 导入 numpy 库，用于数值计算和数组操作
import numpy as np
# 从 PIL 库导入 Image 模块，用于图像处理
from PIL import Image
# 导入 PyTorch 库，用于深度学习相关操作
import torch
# 导入 torchvision 库，提供了图像数据集、模型架构和图像变换等功能
import torchvision
# 从 torchvision 导入 transforms 模块，用于图像的变换操作
from torchvision import transforms
# 导入 os 模块，用于与操作系统进行交互，如文件路径操作
import os 
# 导入 pathlib 模块，用于处理文件路径
import pathlib
# 导入 sys 模块，用于访问 Python 解释器的一些变量和函数，如模块搜索路径
import sys
# 从 tqdm 库导入 tqdm 类，用于在循环中显示进度条
from tqdm import tqdm
# 从 torch.utils.data 导入 Dataset 和 DataLoader 类，Dataset 用于封装数据集，DataLoader 用于批量加载数据
from torch.utils.data import Dataset, DataLoader 

# 获取当前文件所在目录的上上级目录的绝对路径，并将其转换为字符串
package_root  = os.path.dirname(pathlib.Path(__file__).parent.parent.absolute())
# 将上述获取的路径添加到 Python 模块搜索路径中，这样就可以导入该路径下的模块了
sys.path.append(package_root)

# 从 utils 模块中导入 tf_writer 子模块，该模块可能用于将数据写入 TensorBoard
from utils import tf_writer
# 从 dataset.learning_dataset 模块中导入 dataset_wrapper 类，用于封装数据集
from dataset.learning_dataset import dataset_wrapper
# 从 dataset.augmentation 模块中导入 augment_rgb 类，用于 RGB 图像的数据增强
from dataset.augmentation import augment_rgb

# 定义常量，图像的高度
HEIGHT = 240
# 定义常量，图像的宽度
WIDTH = 240
# 定义常量，每个批次的数据数量
BATCH_SIZE = 5
# 定义常量，最大训练轮数
MAX_EPOCH = 20
# 定义常量，使用的数据集名称列表
DATASET = ['qtabaixo']

def image_generator(height, width, batch, n_batches):
    """
    生成随机的图像、掩码和预测数据。

    :param height: 图像的高度
    :param width: 图像的宽度
    :param batch: 每个批次的数据数量
    :param n_batches: 批次的数量
    :return: 生成的图像、掩码和预测数据的张量
    """
    # 生成随机的图像数据，形状为 (n_batches, batch, 3, height, width)
    image = torch.rand(n_batches, batch, 3, height, width)
    # 生成随机的掩码数据，形状为 (n_batches, batch, 1, height, width)
    masks = torch.rand(n_batches, batch, 1, height, width)
    # 生成随机的预测数据，形状为 (n_batches, batch, 1, height, width)
    pred = torch.rand(n_batches, batch, 1, height, width)

    return (image, masks, pred)

def signal_generator(samples):
    """
    生成随机信号和对应的 x 轴数据。

    :param samples: 样本数量
    :return: 生成的随机信号和对应的 x 轴数据的张量
    """
    # 生成随机信号数据，长度为 samples
    signal = torch.rand(samples)
    # 生成对应的 x 轴数据，范围从 0 到 samples - 1
    x_axis = torch.tensor(range(samples))

    return (signal, x_axis)

def synthetic_data_generator():
    """
    生成合成数据，包括图像、掩码、预测数据以及信号数据。

    :return: 包含图像、掩码、预测数据的字典和包含信号数据的字典
    """
    # 调用 image_generator 函数生成图像、掩码和预测数据
    images, masks, preds  = image_generator(HEIGHT, WIDTH, BATCH_SIZE, MAX_EPOCH)
    # 调用 signal_generator 函数生成 F1 分数信号和对应的 epoch 数据
    f1_signal, epoch     = signal_generator(MAX_EPOCH)
    # 调用 signal_generator 函数生成损失信号和对应的 epoch 数据
    loss_signal, epoch   = signal_generator(MAX_EPOCH)

    # 将图像、掩码和预测数据存储在字典中
    images = {'imgs': images, 'masks': masks, 'preds': preds}
    # 将 F1 分数信号、损失信号和 epoch 数据存储在字典中
    signals = {'f1': f1_signal, 'loss': loss_signal, 'epoch': epoch}

    return (images, signals)

def get_data_from_dataset(dataset):
    """
    从数据集中获取图像、掩码和预测数据。

    :param dataset: 数据集对象
    :return: 包含图像、掩码和预测数据的字典
    """
    # 初始化图像数据列表
    image_vector = []
    # 初始化掩码数据列表
    mask_vector  = []
    # 初始化预测数据列表
    pred_vector = []

    # 遍历数据集中的每个样本，使用 tqdm 显示进度条
    for sample in tqdm(dataset):
        # 将样本中的波段数据添加到图像数据列表中
        image_vector.append(sample['bands'])
        # 将样本中的掩码数据添加到掩码数据列表中
        mask_vector.append(sample['mask'])
        # 生成随机的预测数据，并添加到预测数据列表中
        pred_vector.append(torch.rand(BATCH_SIZE, 1, HEIGHT, WIDTH))

    # 将图像数据列表转换为张量，在第 0 维进行堆叠
    image_vector = torch.stack(image_vector, axis=0)
    # 返回包含图像、掩码和预测数据的字典
    return {'imgs': image_vector, 'masks': mask_vector, 'preds': pred_vector}

def test_tf_writer_on_dataset(writer, dataset, mode):
    """
    测试在数据集上使用 tf_writer 写入图像数据。

    :param writer: 用于写入数据的 writer 对象
    :param dataset: 数据集对象
    :param mode: 写入模式
    :return: 布尔值（函数定义中声明了返回类型，但实际未返回）
    """
    # 从数据集中获取图像、掩码和预测数据
    images = get_data_from_dataset(dataset)

    # 从字典中获取图像数据
    imgs = images['imgs']
    # 从字典中获取掩码数据
    masks = images['masks']
    # 从字典中获取预测数据
    pred = images['preds']

    # 遍历图像、掩码和预测数据，使用 tqdm 显示进度条
    for e, (i, m, p) in tqdm(enumerate(zip(imgs, masks, pred))):
        # 调用 tf_writer 模块的 build_tb_frame 函数构建 TensorBoard 所需的帧数据
        tb_frame = tf_writer.build_tb_frame(i, m, p)
        # 调用 writer 的 add_image 方法将帧数据写入 TensorBoard
        writer.add_image(tb_frame, e, mode)

def test_tf_writer_on_synthetic_data(writer, images, signals, mode):
    """
    测试在合成数据上使用 tf_writer 写入图像和信号数据。

    :param writer: 用于写入数据的 writer 对象
    :param images: 包含图像、掩码、预测数据的字典
    :param signals: 包含信号数据的字典
    :param mode: 写入模式
    :return: 布尔值（函数定义中声明了返回类型，但实际未返回）
    """
    # 从字典中获取图像数据
    imgs = images['imgs']
    # 从字典中获取掩码数据
    masks = images['masks']
    # 从字典中获取预测数据
    pred = images['preds']

    # 从字典中获取 epoch 数据
    epoch = signals['epoch']
    # 从字典中获取 F1 分数信号数据
    f1 = signals['f1']
    # 从字典中获取损失信号数据
    loss = signals['loss']

    # 遍历图像、掩码、预测数据和 epoch 数据
    for i, m, p, e in zip(imgs, masks, pred, epoch):
        # 调用 tf_writer 模块的 build_tb_frame 函数构建 TensorBoard 所需的帧数据
        tb_frame = tf_writer.build_tb_frame(i, m, p)
        # 调用 writer 的 add_image 方法将帧数据写入 TensorBoard
        writer.add_image(tb_frame, e, mode)

    # 遍历损失信号、F1 分数信号和 epoch 数据
    for l, f, e in zip(loss, f1, epoch):
        # 调用 writer 的 add_f1 方法将 F1 分数信号数据写入 TensorBoard
        writer.add_f1(f, e, mode)
        # 调用 writer 的 add_loss 方法将损失信号数据写入 TensorBoard
        writer.add_loss(l, e, mode)

if __name__ == '__main__':
    # 定义一个随机字符串，可能用于生成唯一的名称
    RANDOM = "TEST_AUG5"
    # 生成一个名称，包含数据集名称、图像高度、宽度、批次大小和最大训练轮数等信息
    name = ''.join(['_'.join(DATASET), 'h', str(HEIGHT), 'w', str(WIDTH), 'b', str(BATCH_SIZE), 'e', str(MAX_EPOCH)])

    # 调用 synthetic_data_generator 函数生成合成数据
    images, signals = synthetic_data_generator()
    
    # 调用 tf_writer 模块的 writer 函数创建一个 writer 对象，指定保存路径和写入模式
    writer = tf_writer.writer(os.path.join('saved', name + RANDOM), mode=['train', 'val', 'dataset'])

    # 注释掉的代码，原本用于测试在合成数据上使用 tf_writer 写入训练数据
    #test_tf_writer_on_synthetic_data(writer, images, signals, 'train')
    # 注释掉的代码，原本用于测试在合成数据上使用 tf_writer 写入验证数据
    #test_tf_writer_on_synthetic_data(writer, images, signals, 'val')

    # 定义数据集根目录
    root = 'samples'
    # 定义传感器名称
    sensor = 'x7'
    # 定义使用的波段名称列表
    bands = ['R', 'G', 'B']
    # 定义是否进行数据增强的标志
    augment = False
    # 定义使用的数据集名称列表
    set = DATASET
    # 创建一个 augment_rgb 类的实例，用于数据增强
    aug = augment_rgb()

    # 创建一个 dataset_wrapper 类的实例，封装数据集
    dataset = dataset_wrapper(
        root,
        set,
        sensor, 
        bands = {'R': True, 'G': True, 'B': True}, 
        agro_index = {'NDVI': False}, 
        transform = aug, 
        path_type='global',
        fraction = 0.1
    )
    
    # 创建一个 DataLoader 类的实例，用于批量加载数据
    dataset_loader = DataLoader(
        dataset,
        batch_size = BATCH_SIZE,
        shuffle = False,
        num_workers = 0,
        pin_memory=False
    )

    # 调用 test_tf_writer_on_dataset 函数，测试在数据集上使用 tf_writer 写入数据
    test_tf_writer_on_dataset(writer, dataset_loader, 'dataset')