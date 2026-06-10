"""
此文件包含一系列用于数据处理的工具函数，主要涉及图像归一化、标准化、配置文件加载、
栅格图像加载、波段提取以及栅格图像对齐等操作，还定义了一个 `green_ai` 类用于管理相关数据加载任务。
"""

# 导入 yaml 库，用于解析和生成 YAML 格式的文件
import yaml
# 导入 os 库，用于与操作系统进行交互，如文件和目录操作
import os
# 注释掉的代码，原本用于导入 gdal 库，该库用于地理空间数据处理
# from osgeo import gdal
# 注释掉的代码，原本用于导入 rasterio 库，该库用于读写栅格地理空间数据
# import rasterio
# 导入 numpy 库，用于数值计算和数组操作
import numpy as np
# 导入 matplotlib.image 模块，用于读写图像文件
import matplotlib.image as mpimg
# 导入 OpenCV 库，用于计算机视觉任务
import cv2

def normalize(im, min=None, max=None):
    """
    对输入图像进行归一化处理，将图像像素值映射到 [0.0, 1.0] 范围。

    :param im: 输入的图像，为二维 numpy 数组
    :param min: 自定义的最小值，默认为 None
    :param max: 自定义的最大值，默认为 None
    :return: 归一化后的图像，数据类型为 float32
    """
    # 获取图像的宽度和高度
    width, height = im.shape
    # 初始化一个全零的数组，用于存储归一化后的图像，数据类型为 float32
    norm = np.zeros((width, height), dtype=np.float32)
    # 如果指定了最小值和最大值，则使用自定义的归一化公式
    if min is not None and max is not None:
        norm = (im - min) / (max - min)
    else:
        # 否则使用 OpenCV 的归一化函数，将图像归一化到 [0.0, 1.0] 范围
        cv2.normalize(im, dst=norm, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    # 将归一化后小于 0.0 的值设为 0.0
    norm[norm < 0.0] = 0.0
    # 将归一化后大于 1.0 的值设为 1.0
    norm[norm > 1.0] = 1.0
    return norm

# 对输入图像进行标准化处理
def standardization(im):
    """
    对输入的多通道图像进行标准化处理，每个通道分别减去该通道的均值并除以标准差。

    :param im: 输入的多通道图像，为三维 numpy 数组，最后一维表示通道数
    :return: 标准化后的图像
    """
    # 遍历图像的每个通道
    for i in range(im.shape[2]):
        # 对当前通道的图像进行标准化处理，减去均值并除以标准差
        im[:, :, i] = (im[:, :, i] - np.mean(im[:, :, i])) / np.std(im[:, :, i])
    return im

# 加载 YAML 格式的配置文件
def load_config(config_file = 'data_config.yaml'):
    """
    加载指定的 YAML 格式的配置文件。

    :param config_file: 配置文件的路径，默认为 'data_config.yaml'
    :return: 配置文件的内容，以字典形式返回
    """
    # 检查配置文件是否存在
    if not os.path.isfile(config_file):
        # 若文件不存在，抛出 NameError 异常
        raise NameError('File Does not Exist')
    # 打开配置文件并使用 yaml 模块加载内容
    with open(config_file) as f:
        conf_data = yaml.load(f, Loader=yaml.FullLoader)
    return conf_data

# 加载正交栅格图像文件
def load_ortho_raster(File):
    """
    加载指定路径的正交栅格图像文件。

    :param File: 栅格图像文件的路径
    :return: 使用 gdal 打开的图像对象
    """
    # 由于代码中 gdal 导入被注释，此处代码运行会报错，实际使用需要取消注释导入语句
    # 检查文件是否存在
    if not os.path.isfile(File):
        # 若文件不存在，抛出 NameError 异常
        raise NameError('File does not exist')
    from osgeo import gdal
    # 使用 gdal 打开栅格图像文件
    img = gdal.Open(File)
    return img

# 从多光谱图像中提取 RGB 波段并转换为 numpy 数组
def get_rgb_bans(multispectral):
    """
    从多光谱图像中提取前三个波段（RGB），并将其转换为 numpy 数组。

    :param multispectral: 多光谱栅格图像对象（gdal 对象）
    :return: 提取的 RGB 图像，为三维 numpy 数组
    """
    # 由于代码中 gdal 导入被注释，此处代码运行会报错，实际使用需要取消注释导入语句
    # Get and convert  RGB bands to numpy tensor gdal [nxmx6] -> numpy [nxmx3]
    # 
    # get_rgb_bans(multispectral):
    # Input: 
    #  multispectral raster image (gdal) 
    # Output:
    #  RGB 图像的 numpy 数组
    
    # 由于有 3 个波段，将它们分别存储到不同的变量中
    r = multispectral.GetRasterBand(1).ReadAsArray()  # 读取红色通道
    g = multispectral.GetRasterBand(2).ReadAsArray()  # 读取绿色通道
    b = multispectral.GetRasterBand(3).ReadAsArray()  # 读取蓝色通道
    # 将三个通道按深度方向堆叠，形成一个 RGB 图像
    img = np.dstack((r, g, b))

    return img

# 对齐两个栅格图像
def align_rasters(match_ds, src):
    """
    将源栅格图像对齐到匹配图像的投影和地理变换下。

    :param match_ds: 匹配图像的 gdal 对象，作为对齐的参考
    :param src: 源图像的 gdal 对象，需要进行对齐操作
    :return: 对齐后的图像的 gdal 对象
    """
    # 由于代码中 gdal 导入被注释，此处代码运行会报错，实际使用需要取消注释导入语句
    from osgeo import gdal
    # 检查是否存在 "Temp" 文件夹，若不存在则创建
    if not os.path.isdir("Temp"):
        # 若不存在，则创建 Temp 文件夹
        os.mkdir("Temp")
        print("[INF] \"Temp\" folder created!")
        
    outFile = "Temp/out.tif"

    # Source
    src_proj = src.GetProjection()
    # 源图像的地理变换信息
    src_geotrans = src.GetGeoTransform()
    # 源图像的波段数
    src_bands = src.RasterCount
    # We want a section of source that matches this:
    match_proj = match_ds.GetProjection()
    # 匹配图像的地理变换信息
    match_geotrans = match_ds.GetGeoTransform()
    # 匹配图像的宽度
    wide = match_ds.RasterXSize
    # 匹配图像的高度
    high = match_ds.RasterYSize

    # Output / destination
    dst = gdal.GetDriverByName('Gtiff').Create(outFile, wide, high, src_bands, gdal.gdalconst.GDT_Float32)
    # 设置输出图像的地理变换信息
    dst.SetGeoTransform(match_geotrans)
    # 设置输出图像的投影信息
    dst.SetProjection(match_proj)

    # Do the work
    gdal.ReprojectImage(src, dst, src_proj, match_proj, gdal.gdalconst.GRA_NearestNeighbour)
    # 原代码中 os.remove('Temp') 存在问题，'Temp' 是文件夹，不能用 os.remove 删除，可用 shutil.rmtree
    # 此处未删除文件夹，可根据需求添加删除逻辑
    return dst

class green_ai:
    """
    该类用于管理与葡萄园相关的数据加载和路径获取任务，通过配置文件初始化，
    可获取不同类型数据的路径并加载相应数据。
    """
    # 类的构造函数，初始化时加载配置文件
    def __init__(self, config_file):
        """
        类的构造函数，初始化时加载指定的配置文件。

        :param config_file: 配置文件的路径
        """
        # 原代码此处 `config_file = config_file` 存在问题，应为 `self.config_file = config_file`
        self.config_file = config_file
        self.config = load_config(config_file)
    
    # 根据数据集和序列名称获取路径
    def get_path(self, dataset, sequence):
        """
        根据数据集名称和序列名称获取对应的路径。

        :param dataset: 数据集名称
        :param sequence: 序列名称
        :return: 拼接后的完整路径
        """
        # 获取序列路径
        sequence_path = self.config[dataset][sequence]
        # 将根路径和序列路径拼接起来
        dataset_path = os.path.join(self.config['root'], sequence_path)
        return dataset_path

    # 加载多光谱图像
    def load_multispectral(self, multispectralPath):
        """
        加载多光谱图像。

        :param multispectralPath: 多光谱图像所在的路径
        :return: 加载的多光谱图像的 gdal 对象
        """
        # 获取多光谱图像文件的路径
        multispectralFile = self.get_multispectral_path(multispectralPath)
        # 加载多光谱图像
        img = load_ortho_raster(multispectralFile)
        return img
    
    # 加载高清 RGB 图像
    def load_hd_rgb(self, hd_rgbPath):
        """
        加载高清 RGB 图像。

        :param hd_rgbPath: 高清 RGB 图像所在的路径
        :return: 加载的高清 RGB 图像的 gdal 对象
        """
        # 获取高清 RGB 图像文件的路径
        hd_rgbFile = self.get_hd_rgb_path(hd_rgbPath)
        # 加载高清 RGB 图像
        img = load_ortho_raster(hd_rgbFile)
        return img
    
    # 加载数字表面模型（DSM）图像
    def load_dsm(self, dsmPath):
        """
        加载数字表面模型（DSM）图像。

        :param dsmPath: DSM 图像所在的路径
        :return: 加载的 DSM 图像的 gdal 对象
        """
        # 获取 DSM 图像文件的路径
        dsmFile = self.get_dsm_path(dsmPath)
        # 检查文件是否存在
        if not os.path.isfile(dsmFile):
            # 若文件不存在，抛出 NameError 异常
            raise NameError('File does not exist')
        # 加载 DSM 图像
        dsm_img = load_ortho_raster(dsmFile)
        # dsm_img =  rasterio.open(dsmFile,driver="GTiff")
        return dsm_img

    # 加载掩码图像
    def load_mask(self, path):
        """
        加载掩码图像。

        :param path: 掩码图像所在的路径
        :return: 加载的掩码图像的 numpy 数组
        """
        # 获取掩码图像文件的路径
        File = self.get_mask_path(path)
        # 检查文件是否存在
        if not os.path.isfile(File):
            # 若文件不存在，抛出 NameError 异常
            raise NameError('File does not exist')
        
        img = mpimg.imread(File)
        # raster = load_ortho_raster(File)
        return img
        # dsm_img =  rasterio.open(dsmFile,driver="GTiff")
    
    # 获取 DSM 图像的路径
    def get_dsm_path(self, path):
        """
        获取指定路径下 DSM 图像的完整路径。

        :param path: 基础路径
        :return: DSM 图像的完整路径
        """
        return os.path.join(path, 'orthomosaic', 'DSMX7.tif')

    # 获取高清 RGB 图像的路径
    def get_hd_rgb_path(self, path):
        """
        获取指定路径下高清 RGB 图像的完整路径。

        :param path: 基础路径
        :return: 高清 RGB 图像的完整路径
        """
        return os.path.join(path, 'orthomosaic', 'OrtoX7.tif')
    
    # 获取多光谱图像的路径
    def get_multispectral_path(self, path):
        """
        获取指定路径下多光谱图像的完整路径。

        :param path: 基础路径
        :return: 多光谱图像的完整路径
        """
        return os.path.join(path, 'orthomosaic', 'OrtoAltum.tif')
    
    # 获取掩码图像的路径
    def get_mask_path(self, path):
        """
        获取指定路径下掩码图像的完整路径。

        :param path: 基础路径
        :return: 掩码图像的完整路径
        """
        return os.path.join(path, 'orthomosaic', 'mask.png')