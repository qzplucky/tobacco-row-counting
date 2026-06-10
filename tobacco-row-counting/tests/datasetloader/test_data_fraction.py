
# 导入 argparse 模块，用于解析命令行参数。不过在当前文件中未实际使用该模块。
import argparse
# 导入 pathlib 模块，用于处理文件路径。
import pathlib
# 导入 os 模块，提供了与操作系统进行交互的功能，如文件和目录操作。
import os
# 导入 sys 模块，提供对 Python 解释器使用或维护的一些变量的访问，以及与解释器进行交互的函数。
import sys 
# 导入 torch 模块，PyTorch 深度学习库，用于张量计算和构建神经网络。
import torch 
# 导入 tqdm 模块，用于在循环中显示进度条，方便观察程序运行进度。
from tqdm import tqdm

# 获取当前文件所在目录的父目录的父目录的绝对路径，并取其目录名。
# 目的是找到项目的根目录，后续将其添加到 Python 模块搜索路径中。
package_root  = os.path.dirname(pathlib.Path(__file__).parent.parent.absolute())
# 将项目根目录添加到 Python 模块搜索路径中，这样就可以导入项目内的自定义模块。
sys.path.append(package_root)
# 拼接数据集所在目录的路径，数据集存放在项目根目录下的 'dataset' 文件夹中。
dataset_path = os.path.join(package_root,'dataset')
# 将数据集所在目录添加到 Python 模块搜索路径中。
sys.path.append(dataset_path)

# 从 dataset.learning_dataset 模块中导入 dataset_wrapper 类，该类用于包装数据集，方便数据加载和处理。
from dataset.learning_dataset import dataset_wrapper
# 导入 numpy 模块，用于进行高效的数值计算和数组操作。
import numpy as np 

# 定义一个函数，用于生成边界值字典。接收最大值和最小值作为参数。
def generate_bounderies(max,min):
    # 返回一个字典，包含 'img' 和 'mask' 两个键，对应的值均为包含最小值和最大值的 numpy 数组。
    return({'img':np.array([min,max]),'mask':np.array([min,max])})

# 定义一个函数，用于获取 torch 张量的最小值和最大值。接收一个 torch 张量作为参数，返回一个字典。
def get_bound_values(torch_array) -> dict:
    # 使用 torch.min 函数获取张量的最小值，并通过 item() 方法将其转换为 Python 标量。
    # 使用 torch.max 函数获取张量的最大值，并通过 item() 方法将其转换为 Python 标量。
    return({'min': torch.min(torch_array).item() ,'max':torch.max(torch_array).item()})

# 定义一个函数，用于获取数据集中图像和掩码的边界值。接收一个数据集对象作为参数。
def get_data_bounderies(dataset):
    # 初始化一个空列表，用于存储图像的边界值。
    edge_array_img = []
    # 初始化一个空列表，用于存储掩码的边界值。
    edge_array_mask = []

    # 使用 tqdm 包装数据集的迭代过程，显示数据遍历的进度条。
    for sample in tqdm(dataset):
        # 从数据集中取出图像数据，假设数据集中每个样本是一个字典，'bands' 键对应图像数据。
        img = sample['bands']
        # 从数据集中取出掩码数据，假设数据集中每个样本是一个字典，'mask' 键对应掩码数据。
        mask = sample['mask']

        # 调用 get_bound_values 函数，获取图像数据的最小值和最大值。
        edge_img_values = get_bound_values(img)
        # 调用 get_bound_values 函数，获取掩码数据的最小值和最大值。
        mask_edge_values = get_bound_values(mask)
        # 将图像数据的最小值和最大值添加到 edge_array_img 列表中。
        edge_array_img.append([edge_img_values['min'],edge_img_values['max']])
        # 将掩码数据的最小值和最大值添加到 edge_array_mask 列表中。
        edge_array_mask.append([mask_edge_values['min'],mask_edge_values['max']])

    # 返回一个字典，'img' 键对应图像数据的最小最小值和最大最大值，'mask' 键对应掩码数据的最小最小值和最大最大值。
    return({'img': np.array([np.min(np.array(edge_array_img)),np.max(np.array(edge_array_img))]),
            'mask': np.array([np.min(np.array(edge_array_mask)),np.max(np.array(edge_array_mask))])})

# 定义一个函数，用于测试数据集中图像和掩码的值是否在指定范围内。
# 接收数据集对象、下限值和上限值作为参数，下限值默认为 0，上限值默认为 1。
def test_data_bounderies(dataset,lower_bound=0,upper_bound=1):
    # 调用 get_data_bounderies 函数，获取数据集中图像和掩码的边界值。
    edge_cases = get_data_bounderies(dataset)
    # 初始化一个空列表，用于存储每个测试条件的结果。
    test_conditions = []
    # 遍历边界值字典，name 为键（'img' 或 'mask'），array 为对应的值（包含最小值和最大值的数组）。
    for name, array in edge_cases.items():
        # 检查数组中的值是否有小于下限值或者大于上限值的情况。
        if (array<lower_bound).any() or (array > upper_bound).any():
            # 如果有，则打印测试失败信息，包含数据类型（'img' 或 'mask'）、最小值和最大值。
            print("[Test Failed] %s| -> min %lf max %lf"%(name,array[0],array[1]))
            # 将测试结果标记为 False 并添加到 test_conditions 列表中。
            test_conditions.append(False)
        else:
            # 如果没有，则打印测试通过信息，包含数据类型（'img' 或 'mask'）、最小值和最大值。
            print("[Test passed] %s| -> min %lf max %lf"%(name,array[0],array[1])) 
            # 将测试结果标记为 True 并添加到 test_conditions 列表中。
            test_conditions.append(True)

    # 将 test_conditions 列表转换为 numpy 数组，并检查所有元素是否都为 True。
    # 如果都为 True，则返回 True，表示所有测试都通过；否则返回 False。
    return((np.array(test_conditions)==True).all())

# 当该脚本作为主程序运行时，执行以下代码块。
if __name__ == '__main__':
    # 定义数据集的根目录路径。
    root = '/home/tiago/desktop_home/workspace/dataset/learning/'
    # 定义传感器类型。
    sensor = 'x7'
    # 定义波段列表，不过在后续代码中未使用该变量。
    bands = ['nir']
    # 定义是否进行数据增强的标志，此处为不进行增强。
    augment = False
    # 定义要使用的数据集子集名称列表。
    set = ['valdoeiro','esac']

    # 初始化 dataset_wrapper 类的实例，用于包装数据集。
    # 传入数据集根目录、子集名称列表、传感器类型、波段使用情况、农业指数计算情况、
    # 数据变换操作、路径类型和数据采样比例等参数。
    dataset= dataset_wrapper(
                        root,
                        set,
                        sensor, 
                        bands = {'R':True,'G':True,'B':True}, 
                        agro_index = {'NDVI':False}, 
                        transform = None, 
                        path_type='global',
                        fraction = 0.1)

    # 打印使用的数据集子集名称。
    print("Sets:"+f'{dataset.plot}')
    # 打印使用的传感器类型。
    print("Sensor:" + dataset.sensor)
    # 打印数据集的根目录路径。
    print("root:" + dataset.root)
    # 打印数据集中样本的数量。
    print("# samples: %d"%(len(dataset)))

    # 调用 test_data_bounderies 函数，测试数据集中图像和掩码的值是否在 0 到 1 之间，并打印测试结果。
    print("Test: %d"%(test_data_bounderies(dataset,0,1)))
