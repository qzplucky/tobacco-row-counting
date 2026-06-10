# 导入yaml库，用于解析和生成YAML格式的文件
import yaml
# 导入os库，提供了与操作系统进行交互的功能，比如文件和目录操作
import os
# 注释掉的导入语句，若取消注释可导入gdal库，用于地理空间数据处理
# from osgeo import gdal
# 注释掉的导入语句，若取消注释可导入rasterio库，用于地理空间栅格数据处理
# import rasterio
# 导入numpy库，用于数值计算和处理多维数组
import numpy as np
# 从Pillow库中导入Image模块，用于图像处理
from PIL import Image
# 导入matplotlib库的pyplot模块，用于绘制图表
import matplotlib.pyplot as plt

def color_mapper(img, value):
    """
    对输入图像进行数值变换，根据给定的值计算绝对值后取幂。

    :param img: 输入的图像数据，通常是numpy数组
    :param value: 用于幂运算的值
    :return: 经过变换后的图像数据，数据类型为np.float64
    """
    # 计算输入图像的绝对值，然后对其进行幂运算，最后将结果转换为np.float64类型
    ms_rgb_img = np.array((np.abs(img)**(value)), dtype=np.float64)
    # 注释掉的代码，原本是另一种图像变换方式，将图像开4次方后乘以255并转换为np.int32类型
    # ms_rgb_img = np.array((img**(1/4))*255,dtype=np.int32) 
    return ms_rgb_img

def load_subimg(file):
    """
    从指定路径加载以.npy为扩展名的文件。

    :param file: 文件路径（不包含.npy扩展名）
    :return: 加载的numpy数组
    """
    # 拼接文件路径，添加.npy扩展名，然后使用np.load加载文件
    array = np.load(file + '.npy')
    return array

def load_config(config_file = 'data_config.yaml'):
    """
    加载指定的YAML配置文件。

    :param config_file: 配置文件的路径，默认为'data_config.yaml'
    :return: 解析后的配置数据
    """
    # 检查指定的配置文件是否存在
    if not os.path.isfile(config_file):
        # 若文件不存在，抛出NameError异常并给出提示信息
        raise NameError('File Does not Exist')
    # 以默认模式打开配置文件，使用yaml库的FullLoader解析YAML内容
    #conf_data = yaml.load(open(config_file), Loader=yaml.FullLoader)
    with open(config_file, "rb") as f:
        conf_data = yaml.load(f, Loader=yaml.FullLoader)

    return conf_data

def save_config(session, param):
    """
    将配置参数保存到指定的YAML文件中。

    :param session: 要保存的文件路径
    :param param: 要保存的配置参数
    """
    # 以写入模式打开指定文件
    with open(session, 'w') as file:
        # 使用yaml库的dump方法将配置参数写入文件
        documents = yaml.dump(param, file)

def get_files(dir):
    """
    返回指定目录中的文件信息。

    :param dir: 目标目录路径
    :return: 包含目录路径、文件名列表（不含扩展名）和文件类型的字典；若目录不存在则返回空列表
    """
    '''
    return files in a directory
    @param dir (string) target direcotry
    @retrun (list): list of files  
    原注释存在拼写错误，@retrun 应为 @return，direcotry 应为 directory
    '''
    # 检查指定路径是否为目录
    if not os.path.isdir(dir):
        # 若不是目录，返回空列表
        return list([])

    # 获取目录下的所有文件和文件夹名称
    files = os.listdir(dir)
    #if not end:
    # 提取每个文件的名称（去掉扩展名）
    new_files = [f.split('.')[0] for f in files]
    # Runs only when DEBUG FLAG == TRUE
    # 获取第一个文件的扩展名
    t = files[0].split('.')[1]
    # 返回包含目录路径、文件名列表（不含扩展名）和文件类型的字典
    return {'root': dir, 'files': new_files, 'file_type': t}


