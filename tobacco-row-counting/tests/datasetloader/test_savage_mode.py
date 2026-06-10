
# 导入 argparse 模块，用于解析命令行参数。不过在当前文件中未实际使用该模块
import argparse
# 导入 pathlib 模块，用于处理文件路径
import pathlib
# 导入 os 模块，提供了与操作系统进行交互的功能，如文件和目录操作
import os
# 导入 sys 模块，提供了一些变量和函数，用于操作 Python 解释器相关的功能，这里用于修改模块搜索路径
import sys 
# 导入 torch 库，它是一个深度学习框架，提供了张量计算和自动求导等功能
import torch 
# 导入 tqdm 库，用于在循环中显示进度条，方便查看程序运行进度
from tqdm import tqdm

# 获取当前文件所在目录的父目录的父目录的绝对路径，再取该路径的父目录，将其作为包的根目录
package_root  = os.path.dirname(pathlib.Path(__file__).parent.parent.absolute())
# 将包的根目录添加到 Python 模块搜索路径中，这样就可以导入该目录下的模块了
sys.path.append(package_root)
# 拼接数据集所在的路径，数据集存放在包根目录下的 'dataset' 文件夹中
dataset_path = os.path.join(package_root, 'dataset')
# 将数据集所在路径添加到 Python 模块搜索路径中
sys.path.append(dataset_path)

# 从 dataset.learning_dataset 模块中导入 dataset_wrapper 类，该类用于包装数据集
from dataset.learning_dataset import dataset_wrapper
# 导入 numpy 库，用于进行科学计算，如数组操作等
import numpy as np 

# 定义一个函数，用于生成边界值字典，接收最大值和最小值作为参数
def generate_bounderies(max, min):
    # 返回一个字典，包含 'img' 和 'mask' 两个键，对应的值都是包含最小值和最大值的 numpy 数组
    return({'img':np.array([min, max]), 'mask':np.array([min, max])})

# 定义一个函数，用于获取 torch 张量的最小值和最大值，使用类型注解表明返回值是字典类型
def get_bound_values(torch_array) -> dict:
    # 返回一个字典，包含 'min' 和 'max' 两个键，对应的值分别是张量的最小值和最大值，并转换为 Python 标量
    return({'min': torch.min(torch_array).item(), 'max': torch.max(torch_array).item()})

# 定义一个函数，用于获取数据集中所有样本的图像和掩码的最小、最大值
def get_data_bounderies(dataset):
    # 初始化一个空列表，用于存储图像的边界值
    edge_array_img = []
    # 初始化一个空列表，用于存储掩码的边界值
    edge_array_mask = []

    # 使用 tqdm 包装数据集的迭代过程，显示遍历数据集的进度条
    for sample in tqdm(dataset):
        # 从样本中获取图像数据，键为 'bands'
        img = sample['bands']
        # 从样本中获取掩码数据，键为 'mask'
        mask = sample['mask']

        # 调用 get_bound_values 函数，获取图像数据的最小值和最大值
        edge_img_values = get_bound_values(img)
        # 调用 get_bound_values 函数，获取掩码数据的最小值和最大值
        mask_edge_values = get_bound_values(mask)
        # 将图像数据的最小值和最大值添加到 edge_array_img 列表中
        edge_array_img.append([edge_img_values['min'], edge_img_values['max']])
        # 将掩码数据的最小值和最大值添加到 edge_array_mask 列表中
        edge_array_mask.append([mask_edge_values['min'], mask_edge_values['max']])

    # 返回一个字典，包含 'img' 和 'mask' 两个键，对应的值分别是图像和掩码的全局最小、最大值组成的 numpy 数组
    return({'img': np.array([np.min(np.array(edge_array_img)), np.max(np.array(edge_array_img))]),
            'mask': np.array([np.min(np.array(edge_array_mask)), np.max(np.array(edge_array_mask))])})

# 定义一个函数，用于测试数据集中图像和掩码的值是否在指定范围内
def test_data_bounderies(dataset, lower_bound=0, upper_bound=1):
    # 调用 get_data_bounderies 函数，获取数据集的边界值
    edge_cases = get_data_bounderies(dataset)
    # 初始化一个空列表，用于存储每个测试条件的结果
    test_conditions = []
    # 遍历边界值字典，获取每个键（'img' 或 'mask'）和对应的值
    for name, array in edge_cases.items():
        # 检查数组中是否有小于下限或大于上限的值
        if (array < lower_bound).any() or (array > upper_bound).any():
            # 如果有，则打印测试失败信息，包含数据类型、最小值和最大值
            print("[Test Failed] %s| -> min %lf max %lf" % (name, array[0], array[1]))
            # 将测试结果设为 False 并添加到 test_conditions 列表中
            test_conditions.append(False)
        else:
            # 如果没有，则打印测试通过信息，包含数据类型、最小值和最大值
            print("[Test passed] %s| -> min %lf max %lf" % (name, array[0], array[1])) 
            # 将测试结果设为 True 并添加到 test_conditions 列表中
            test_conditions.append(True)

    # 将 test_conditions 列表转换为 numpy 数组，检查所有测试条件是否都为 True，返回该结果
    return((np.array(test_conditions) == True).all())

# 主程序入口，当脚本作为主程序运行时执行以下代码
if __name__ == '__main__':
    # 定义数据集的根目录，这里设置为 'samples'
    root = 'samples'
    # 定义使用的传感器类型，这里设置为 'x7'
    sensor = 'x7'
    # 定义要使用的波段，这里设置为红、绿、蓝三个波段
    bands = ['R', 'G', 'B']
    # 定义是否进行数据增强，这里设置为不进行增强
    augment = False
    # 定义要使用的数据集子集，这里设置为 'qtabaixo'
    set = ['qtabaixo']

    # 初始化 dataset_wrapper 类的实例，创建数据集对象
    dataset = dataset_wrapper(
        root,  # 数据集根目录
        set,  # 数据集子集
        sensor,  # 传感器类型
        bands = {'R': True, 'G': True, 'B': True},  # 要使用的波段
        agro_index = {'NDVI': False},  # 要计算的农业指数，这里不计算 NDVI
        transform = None,  # 数据变换操作，这里不进行变换
        path_type='global',  # 路径类型，设置为全局路径
        fraction = None,  # 数据采样比例，这里不进行采样
        savage_mode=True  # 是否开启 savage 模式
    )

    # 打印数据集的地块信息
    print("Sets:" + f'{dataset.plot}')
    # 打印数据集使用的传感器信息
    print("Sensor:" + dataset.sensor)
    # 打印数据集的根目录信息
    print("root:" + dataset.root)
    # 打印数据集中样本的数量
    print("# samples: %d" % (len(dataset)))

    # 调用 test_data_bounderies 函数对数据集进行测试，并打印测试结果
    print("Test: %d" % (test_data_bounderies(dataset, 0, 1)))
