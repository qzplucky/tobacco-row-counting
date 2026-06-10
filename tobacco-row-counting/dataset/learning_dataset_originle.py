"""
此模块定义了用于处理分割学习数据集的类和函数，
包括文件获取、数据预处理、数据增强以及数据集加载等功能。
"""
# 导入操作系统相关功能的模块
import os
# 导入系统相关功能的模块
import sys 
# 导入路径处理模块
import pathlib

import rasterio
# 从SciPy库中导入图像处理相关的模块
from scipy import ndimage, misc
# 从PyTorch的C扩展模块中导入错误报告类
from torch._C import ErrorReport

# 获取当前文件所在目录的父目录路径
dir_path = os.path.dirname(pathlib.Path(__file__).resolve().parent)
# 注释掉的代码，原本用于获取当前文件所在目录的父目录路径，方法不同
# dir_path = os.path.dirname(os.path.realpath(__file__).parent)

# 将获取的目录路径插入到Python模块搜索路径中，索引为1
sys.path.insert(1, dir_path)

# 导入用于绘制图表的模块
import matplotlib.pyplot as plt
# 从PyTorch的工具库中导入数据集和数据加载器类
from torch.utils.data import Dataset, DataLoader 
# 导入NumPy库，用于处理多维数组和矩阵
import numpy as np

# 导入自定义农业相关工具模块
import utils.agro_utils as agro 
# 从torchvision中导入变换模块
from torchvision import transforms as trans  
# 导入PyTorch库
import torch 
# 从torchvision的变换模块中导入函数式接口
from torchvision.transforms import functional as F
# 导入随机数生成模块
import random
# 导入图像数据增强库
import albumentations as A
# 从自定义工具模块中导入数据处理工具
from  utils import data_utils
# 注释掉的导入语句，用于导入可视化工具
#from utils.vis_utils import vis
# 从自定义数据工具模块中导入归一化函数
from utils.data_utils import normalize
# 导入PyTorch的数据工具模块
import torch.utils.data as torch_utils
# 导入用于处理地理空间栅格数据的模块
#import rioxarray
# 从Pillow库中导入图像操作模块
from PIL import Image
# 从torchvision中导入变换模块
from torchvision import transforms
# 从自定义模块中导入RGB图像增强类
from dataset.augmentation import augment_rgb
import warnings
# 核心：屏蔽 rasterio 的 无地理配准警告
warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)

# 定义最大旋转角度常量
MAX_ANGLE = 180
# 定义波段名称到索引的映射字典
band_to_indice = {'R':0,'G':1,'B':2,'RE':3,'NIR':4,'thermal':5}
# 定义数据集标签到索引的映射字典
dataset_label_to_indice = {'esac1':'esac1','esac2':'esac2','data1':'data1','data2':'data2','data3':'data3'
                           }
# 定义数据集名称列表
DATASET_NAMES = ['esac','esac1','data1','data2','data3']

def fetch_files(folder):
    """
    获取指定文件夹中的所有文件。

    :param folder: 目标文件夹路径
    :return: 文件夹中所有文件的列表
    """
    dir = os.path.join(folder)
    # 检查路径是否为目录，如果不是则抛出NameError异常
    if not os.path.isdir(dir):
        raise NameError(dir)
    # 遍历目录，返回所有文件的列表
    return([f for f in os.listdir(dir) if os.path.isfile(os.path.join(dir, f))])

def match_files(sub_raster_files,sub_mask_files):
    """
    以子栅格文件为参考，匹配对应的掩码文件。

    :param sub_raster_files: 子栅格文件列表
    :param sub_mask_files: 子掩码文件列表
    :return: 匹配的文件列表
    """
    # 初始化匹配文件列表
    matched_files = []
    # 遍历子栅格文件和子掩码文件
    for img,msk in zip(sub_raster_files,sub_mask_files):
        # 如果图像文件和掩码文件不相等，则添加到匹配列表中
        if img != msk:
            matched_files.append(img)
    return(matched_files)

def get_files(dir):
    """
    返回指定目录中的文件信息。

    :param dir: 目标目录路径
    :return: 包含目录路径、文件名列表和文件类型的字典
    """
    # 检查路径是否为目录，如果不是则返回空列表
    if not os.path.isdir(dir):
        return(list([]))
    # 获取目录下的所有文件
    files = os.listdir(dir)
    # 提取文件名（去掉扩展名）
    new_files = [f.split('.')[0] for f in files]
    # 获取第一个文件的扩展名
    t = files[0].split('.')[1]
    return({'root':dir,'files':new_files,'file_type':t})

def comp_agro_indices(bands, indices_to_compute):
    """
    计算指定的农业指数。

    :param bands: 波段数据
    :param indices_to_compute: 需要计算的农业指数字典
    :return: 计算得到的农业指数
    """
    # 获取需要计算的农业指数
    indices_to_use  = indices_to_compute

    if indices_to_use['NDVI'] == True:
        # 获取红边波段数据
        red  = bands[:,:,band_to_indice['RE']]
        # 获取近红外波段数据
        nir  = bands[:,:,band_to_indice['NIR']]
        # 计算NDVI指数并进行归一化，然后扩展维度
        ndvi = np.expand_dims(data_utils.normalize(agro.NDVI(nir,red)),axis=2)

        indices = ndvi
    return(ndvi)

def preprocessing(img,values):
    """
    对图像进行预处理。

    :param img: 输入图像
    :param values: 预处理所需的值
    :return: 预处理后的图像
    """
    # 调整图像维度顺序
    img = img.transpose(2,0,1)
    # 初始化归一化后的波段列表
    nrom_bands = []
    # 遍历每个波段
    for i,C in enumerate(img):
        # 对波段进行归一化处理
        C = data_utils.normalize(C)
        nrom_bands.append(C)
    # 将列表转换为元组
    nrom_bands = tuple(nrom_bands)
    # 将归一化后的波段堆叠起来
    nrom_bands = np.stack(nrom_bands)
    # 调整维度顺序
    nrom_bands = nrom_bands.transpose(1,2,0)
    return(nrom_bands)

def preprocessingv3(img,mean=0,std=1):
    """
    使用PyTorch的变换对图像进行预处理。

    :param img: 输入图像
    :param mean: 归一化的均值，默认为0
    :param std: 归一化的标准差，默认为1
    :return: 预处理后的图像
    """
    # 定义归一化变换组合
    transform_norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    # 应用变换并转换为NumPy数组
    nrom_bands = transform_norm(img).numpy()
    # 调整维度顺序
    nrom_bands = np.transpose(nrom_bands,(1,2,0))
    return(nrom_bands)

def preprocessingv2(img,mean=0,std=1):
    """
    对图像进行预处理。

    :param img: 输入图像
    :param mean: 归一化的均值，默认为0
    :param std: 归一化的标准差，默认为1
    :return: 预处理后的图像
    """
    # 将图像数据类型转换为float32并除以255
    img = img.astype(np.float32)/255
    # 定义归一化变换组合
    transform_norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0], std=[1])
        # 注释掉的代码，原本用于使用特定的均值和标准差进行归一化
        #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # 应用变换并转换为NumPy数组
    nrom_bands = transform_norm(img).numpy()
    # 调整维度顺序
    nrom_bands = np.transpose(nrom_bands,(1,2,0))
    return(nrom_bands)

def split_data_plots(file_array):
    """
    根据文件名中的信息将文件数组按地块进行分割。

    :param file_array: 文件数组
    :return: 按地块分割后的文件数组
    """
    # 初始化地块列表
    plots = []
    # 遍历文件数组
    for file_name in file_array:
        # 从文件名中提取地块编号并添加到列表中
        plots.append(int(file_name.split('\\')[-1].split('.')[0].split('_')[-1][0]))
    # 获取唯一的地块编号
    u_plots = np.unique(plots)
    # 初始化按地块分割后的文件数组
    data_p_plots = []
    # 遍历唯一的地块编号
    for un in u_plots:
        # 获取该地块编号对应的文件索引
        indx = np.where(plots==un)[0]
        # 将对应索引的文件添加到按地块分割后的数组中
        data_p_plots.append(np.array(file_array)[indx])
    return(np.array(data_p_plots))

def tif2pixel(array):
    """
    将TIFF图像数据转换为像素值。

    :param array: 输入的TIFF图像数据
    :return: 转换后的像素值数组
    """
    return(((array ** (1/3)) * 255).astype(np.uint8))

def load_file(file_path: str):
    if not os.path.isfile(file_path):
        raise FileNotFoundError(file_path)

    ext = os.path.splitext(file_path)[1].lower()  # ".tif" / ".tiff" / ".png" ...
    name = os.path.splitext(os.path.basename(file_path))[0]

    if ext in [".tif", ".tiff"]:
        with rasterio.open(file_path) as src:
            arr = src.read()  # (C,H,W)
        # -> (H,W,C)
        arr = np.moveaxis(arr, 0, -1)

        # 你的 RGB tile 是 uint8，这里保持不动即可
        # 如果未来遇到 uint16，再考虑拉伸/归一化
        return arr, name

    if ext in [".png", ".jpg", ".jpeg", ".bmp"]:
        arr = np.array(Image.open(file_path))
        # 若是 RGBA，转 RGB
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return arr.astype(np.uint8), name

    # 其他类型按需处理
    arr = np.load(file_path)
    return arr, name

def build_global(file_structure):
    """
    根据文件结构构建全局文件路径列表。

    :param file_structure: 文件结构字典，包含根目录、文件名列表和文件类型
    :return: 全局文件路径列表
    """
    # 获取文件名列表
    files = file_structure['files']
    # 获取根目录
    root = file_structure['root']
    # 获取文件类型
    file_type = file_structure['file_type']
    return([os.path.join(root,f)+ '.' + file_type for f in files])

#构建路径 ：根据数据集根目录、地块名称和传感器名称构建完整路径
class greenAIDataStruct():
    """
    定义一个用于管理greenAI数据集文件结构的类。
    """
    def __init__(self,root,vineyard_plot,sensor):
        """
        初始化类的实例。

        :param root: 数据集根目录
        :param vineyard_plot: 葡萄园地块列表
        :param sensor: 传感器名称
        """
        self.root = root
        self.plot = vineyard_plot  # 葡萄园地块列表
        self.sensor = sensor  # 传感器名称
        # 构建绝对路径列表
        self.paths = [ os.path.join(root,p,sensor) for p in vineyard_plot]

    def fetch_files(self,path):
        """
        获取指定路径下的图像文件和掩码文件。

        :param path: 目标路径
        :return: 全局图像文件列表和全局掩码文件列表
        """
        # 初始化图像数组
        image_array = np.array([])
        # 初始化全局图像数组
        global_img_array = np.array([])
        # 构建图像目录路径
        img_dir = os.path.join(path,'images')
        # 构建掩码目录路径
        mask_dir = os.path.join(path,'masks')
        # 获取图像文件结构
        img_struct= get_files(img_dir)
        # 获取掩码文件结构
        msk_struct= get_files(mask_dir)

        if len(img_struct)==0 or len(msk_struct)==0 :
            # 如果图像或掩码文件结构为空，则抛出NameError异常
            raise NameError

        # 获取图像文件名列表
        img_files = img_struct['files']
        # 获取掩码文件名列表
        mask_files = msk_struct['files']

        # 对图像文件名列表进行排序
        imgs  = sorted(img_files)
        # 对掩码文件名列表进行排序
        masks = sorted(mask_files)
        # 匹配图像文件和掩码文件
        matches = match_files(imgs,masks)

        if len(matches):
            # 如果有不匹配的文件，则打印错误信息
            print("ERROR Files do not match:" + f'{matches}')
        # 构建全局图像文件路径列表
        g_im_files = build_global(img_struct)
        # 构建全局掩码文件路径列表
        g_mask_files = build_global(msk_struct)

        return(g_im_files,g_mask_files)

    def fetch_imgs_files(self):
        """
        获取图像文件。

        :return: 调用fetch_files方法获取图像文件
        """
        return( self.fetch_files('images'))

    def fetch_mask_files(self):
        """
        获取掩码文件。

        :return: 调用fetch_files方法获取掩码文件
        """
        return(self.fetch_files('masks'))

    def get_data_files(self,path_type = 'global',fraction = None):
        """
        获取数据文件列表。

        :param path_type: 路径类型，默认为'global'
        :param fraction: 数据采样比例，默认为None
        :return: 包含图像文件列表和掩码文件列表的字典
        """
        # 初始化图像文件列表
        img_file_list = []
        # 初始化掩码文件列表
        mask_file_list = []
        # 遍历路径列表
        for path in self.paths:
            # 获取图像文件和掩码文件
            img_files,mask_file = self.fetch_files(path)
            img_file_list.extend(img_files)
            mask_file_list.extend(mask_file)

        # 将图像文件列表转换为NumPy数组
        img_file_list = np.array(img_file_list)
        # 将掩码文件列表转换为NumPy数组
        mask_file_list = np.array(mask_file_list)

        if fraction != None and fraction > 0 and fraction <1:
            # 如果采样比例不为None且在0到1之间，则进行采样
            n_samples = len(img_file_list)
            mask_n_sample = len(mask_file_list)
            n_select_samples = int(fraction*n_samples)
            # 生成线性索引
            setp = int(n_samples/n_select_samples)
            select_samples_idx = np.array(range(0, n_samples,setp))
            if select_samples_idx.max()>mask_n_sample or \
                select_samples_idx.max()>n_samples:
                # 如果索引超出范围，则抛出ValueError异常
                raise ValueError("[Fraction] indices do not match")

            img_file_list = img_file_list[select_samples_idx]
            mask_file_list = mask_file_list[select_samples_idx]

        return({'imgs':img_file_list,'masks':mask_file_list})

    def load_data_to_RAM(self,data):
        """
        将数据加载到内存中。

        :param data: 包含图像文件列表和掩码文件列表的字典
        :return: 包含图像向量和掩码向量的字典
        """
        # 初始化图像向量
        image_vector = []
        # 初始化掩码向量
        mask_vector  = []
        # 将图像文件和掩码文件配对
        data = zip(data['imgs'],data['masks'])
        for img_file, mask_file in data:
            # 加载图像文件
            img,name = self.load_im(img_file)
            # 加载掩码文件
            mask,name = self.load_bin_mask(mask_file)
            image_vector.append(img)
            mask_vector.append(mask)

        # 注释掉的代码，原本用于将图像向量堆叠起来
        #image_vector = np.stack(image_vector,axis=0)
        return({'imgs':image_vector,'masks':mask_vector})

    def load_data(self,itr):
        """
        加载指定索引的数据。

        :param itr: 数据索引
        :return: 图像、掩码和文件名
        """
        # 此处使用了未定义的self.savage_mode，代码存在问题
        if self.savage_mode:
            # 如果处于savage模式，数据已经加载到内存中
            img = self.imgs[itr]
            mask = self.masks[itr]
            name = ''
        else:
            # 否则，从文件中加载数据
            img_file = self.imgs[itr]
            mask_file = self.masks[itr]

            img,name = self.load_im(img_file)
            mask,name = self.load_bin_mask(mask_file)
        return(img,mask,name)

class dataset_wrapper(greenAIDataStruct):
    """
    定义一个数据集包装类，继承自greenAIDataStruct类。
    """
    def __init__(self, root,
                        vineyard_plot,sensor,
                        bands = {'R':True,'G':True,'B':True},
                        agro_index = {'NDVI':False},
                        transform = None,
                        path_type='global',
                        fraction = None,
                        savage_mode=False):
        """
        初始化类的实例。

        :param root: 数据集根目录
        :param vineyard_plot: 葡萄园地块列表
        :param sensor: 传感器名称
        :param bands: 需要使用的波段字典，默认为{'R':True,'G':True,'B':True}
        :param agro_index: 需要计算的农业指数字典，默认为{'NDVI':False}
        :param transform: 数据变换操作，默认为None
        :param path_type: 路径类型，默认为'global'
        :param fraction: 数据采样比例，默认为None
        :param savage_mode: 数据加载模式，默认为False
        """
        # 调用父类的构造函数
        super(dataset_wrapper, self).__init__(root,vineyard_plot,sensor)

        self.savage_mode = savage_mode  # 数据加载模式标志
        # True表示所有数据在开始时加载到内存中；False表示在操作时加载数据

        self.bands_to_use   = bands  # 需要使用的波段
        self.agro_index =   agro_index  # 需要计算的农业指数
        self.transform  =   transform  # 数据变换操作
        self.sensor     =   sensor  # 传感器名称

        # 获取数据文件
        self.data   = self.get_data_files(fraction=fraction)

        if savage_mode:
            # 如果处于savage模式，将数据加载到内存中
            self.data = self.load_data_to_RAM(self.data )

        # 将图像数据转换为NumPy数组
        self.imgs   = np.array(self.data['imgs'])
        # 将掩码数据转换为NumPy数组
        self.masks  = np.array(self.data['masks'])

        # 定义输入通道信息
        self.input_channels = {'bands':bands,'indices':agro_index}
        # 定义颜色值
        self.color_value =  0

    def __getitem__(self,itr):
        """
        获取指定索引的数据。

        :param itr: 数据索引
        :return: 包含波段、掩码、农业指数、文件名和路径的字典
        """
        # 加载指定索引的数据
        img,mask,name = self.load_data(itr)
        # 初始化农业指数数组
        agro_indice = np.array([])

        if self.transform:
            # 如果存在数据变换操作，则应用变换
            img,mask,agro_indice = self.transform(img,mask,agro_indice)

        # 对图像进行预处理
        img = preprocessingv2(img, self.color_value)

        # 将掩码转换为张量
        mask = transforms.ToTensor()(mask)
        # 将图像转换为张量
        img  = transforms.ToTensor()(img)
        # 保证 mask: (1,H,W) float32 且二值
        mask = (mask > 0.5).float()
        #print("after aug/preprocess:", img.shape, img.dtype, "mask:", mask.shape, mask.dtype)
        # 注释掉的代码，原本用于将农业指数转换为张量
        #agro_indice = torch.from_numpy(agro_indice).type(torch.FloatTensor)

        # 获取路径名称
        path_name = self.paths[0]
        img_file = self.imgs[itr]
        img_name = os.path.splitext(os.path.basename(img_file))[0]

        # 构建数据批次字典
        batch = {'bands':img,'mask':mask,'indices':[],'name':img_name,'path':img_file}
        return(batch)

    def __len__(self):
        """
        获取数据集的长度。

        :return: 图像数据的长度
        """
        return(len(self.imgs))

    def load_im(self,file):
        """
        加载图像文件。

        :param file: 图像文件路径
        :return: 加载的图像数组和文件名
        """
        # 打印图像文件信息，注释掉的代码
        #print("Image: " + file)
        # 加载文件
        array,name = load_file(file)
        if self.sensor == 'altum':  # 多光谱波段
            # 获取需要使用的波段索引
            bands_idx = [band_to_indice[key] for key,value in self.bands_to_use.items() if value == True]
            array =  array[:,:,bands_idx]
            # 将TIFF数据转换为像素值
            array  = tif2pixel(array)
        else:  # HD
            bands_idx = [0,1,2]
            array =  array[:,:,bands_idx]
        return(array,name)

    def load_bin_mask(self,file):
        """
        加载二进制掩码文件。

        :param file: 掩码文件路径
        :return: 加载的掩码数组和文件名
        """
        # 打印掩码文件信息，注释掉的代码
        #print("Mask: " + file)
        # 加载文件
        array,name = load_file(file)
        if len(array.shape)>2:
            # 如果掩码数组维度大于2，则取第一个通道
            array = array[:,:,0]
        # 扩展掩码数组维度并归一化
        mask = np.expand_dims(array,axis=-1)/255

        # 将掩码值大于0.5的设为1，小于等于0.5的设为0
        mask[mask>0.5]  = 1
        mask[mask<=0.5] = 0

        return(mask,name)

class dataset_loader():
    """
    定义一个数据集加载器类。
    """
    def __init__(self,
                    root,
                    sensor,
                    bands ,
                    agro_index ,
                    augment = False,
                    trainset=['esac1','esac2'],
                    testset = ['Valdoeiro'],
                    batch_size = 1,
                    shuffle = True,
                    workers = 1,
                    debug = True,
                    fraction = {'train':None, 'test':None},
                    savage_mode=0):
        """
        初始化类的实例。

        :param root: 数据集根目录
        :param sensor: 传感器名称
        :param bands: 需要使用的波段字典
        :param agro_index: 需要计算的农业指数字典
        :param augment: 是否进行数据增强，默认为False
        :param trainset: 训练集地块列表，默认为['esac1','esac2']
        :param testset: 测试集地块列表，默认为['Valdoeiro']
        :param batch_size: 批次大小，默认为1
        :param shuffle: 是否打乱数据，默认为True
        :param workers: 数据加载的工作进程数，默认为1
        :param debug: 是否开启调试模式，默认为True
        :param fraction: 训练集和测试集的数据采样比例字典，默认为{'train':None, 'test':None}
        :param savage_mode: 数据加载模式，默认为0
        """
        self.sensor = sensor
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.workers = workers
        self.debug = debug
        self.bands = bands

        # 初始化测试集数据加载器
        self.test_loader = None
        # 初始化训练集数据加载器
        self.train_loader = None

        if debug == True:
            # 如果开启调试模式，则打印相关信息
            print("---"*10)
            print("[INF] DATASET_LOADER")
            print("[INF] Sensor:",sensor)
            print("[INF] Test Plot:",' '.join(testset))
            print("[INF] Train Plot:",' '.join(trainset))

        if not self.sensor in ['altum','x7']:
            # 如果传感器名称不在有效列表中，则抛出NameError异常
            raise NameError("Sensor name is not valid: " + self.sensor)


        aug = None
        if augment == True:
            # 如果需要进行数据增强，则初始化增强操作
            aug = augment_rgb()
        # 检查测试集地块是否在有效数据集中
        test_cond = [True for name in testset if name in DATASET_NAMES]

        if test_cond:
            # 如果测试集地块有效，则初始化测试集数据集包装器
            self.test  = dataset_wrapper(   root,
                                            testset,
                                            sensor,
                                            bands,
                                            fraction = fraction['test'],
                                            savage_mode=savage_mode
                                        )

            # 初始化测试集数据加载器
            self.test_loader = DataLoader(  self.test,
                                            batch_size = 1,
                                            shuffle = False,
                                            num_workers = self.workers,
                                            pin_memory=False
                                        )

        # 检查训练集地块是否在有效数据集中
        train_cond = [True for name in trainset if name in DATASET_NAMES]

        if train_cond:
            # 如果训练集地块有效，则初始化训练集数据集包装器
            self.train  = dataset_wrapper(root,
                                        trainset,
                                        sensor,
                                        bands,
                                        transform = aug,
                                        fraction = fraction['train'],
                                        savage_mode=savage_mode
                                        )
            # 初始化训练集数据加载器
            self.train_loader = DataLoader( self.train,
                                            batch_size = self.batch_size,
                                            shuffle = self.shuffle,
                                            num_workers = self.workers,
                                            pin_memory=False
                                        )

        if debug == True:
            if not self.train_loader == None:
                # 如果训练集数据加载器不为None，则打印训练集数据加载器的长度
                print("[INF] Train: %d"%(len(self.train_loader)))
            else:
                print("[INF] Train:" + str(self.train_loader))

            if not self.test_loader == None:
                # 如果测试集数据加载器不为None，则打印测试集数据加载器的长度
                print("[INF] Test: %d"%(len(self.test_loader)))
            else:
                print("[INF] Test:" + str(self.test_loader))
            # 打印批次大小
            print("[INF] Batch Size: %d"%(self.batch_size))
            # 打印是否打乱数据
            print("[INF] Shuffle: %d"%(self.shuffle))
            # 打印数据加载的工作进程数
            print("[INF] Workers: %d"%(self.workers))
            # 打印是否进行数据增强
            print("[INF] Augment: %d"%(augment))
            # 打印数据加载模式
            print("[INF] Savage mode: %d"%(savage_mode))

            print("---"*10)

    def get_train_loader(self):
        """
        获取训练集数据加载器。

        :return: 训练集数据加载器
        """
        return(self.train_loader)
    
    def get_test_loader(self):
        """
        获取测试集数据加载器。

        :return: 测试集数据加载器
        """
        return(self.test_loader)

# ==================================================================================================================
# TESTS 

def TEST_FRACTION(root,fraction = None):
    """
    测试数据采样比例的函数。

    :param root: 数据集根目录
    :param fraction: 数据采样比例，默认为None
    """
    # 初始化数据集包装器
    multispectral_test = dataset_wrapper(root,
                                            ['esac2'],
                                            'RGBX7',
                                            bands = {'R':True,'G':True,'B':True},
                                            agro_index = {'NDVI':True},
                                            fraction = fraction)
    
    # 注释掉的导入语句，原本用于获取文件和函数名
    #from utils.scrip_utils import __FILE__,__FUNC__
    # 打印测试信息
    print("[INF] " + "TEST_FRACTION" + "DATASET fraction {} samples {}".format(fraction,len(multispectral_test)))

def TEST_PLOT_DATA(root,fraction = None, pause = 1):
    """
    测试数据可视化的函数。

    :param root: 数据集根目录
    :param fraction: 数据采样比例，默认为None
    :param pause: 可视化暂停时间，默认为1秒
    """
    # 注释掉的代码，原本用于初始化数据增强操作
    #aug = augmentation()
    # 初始化数据集包装器
    multispectral_test = dataset_wrapper(root,
                                        ['esac1'],
                                        'Multispectral',
                                        bands = {'NIR':True},
                                        agro_index = {'NDVI':True}, 
                                        # 此处使用了未定义的aug，代码存在问题
                                        #transform = aug,
                                        fraction = fraction)

    # 创建一个绘图窗口
    fig, ax1 = plt.subplots(1, 1)
    # 开启交互模式
    plt.ion()
    # 显示绘图窗口
    plt.show()

    for i in range(len(multispectral_test)):
        # 遍历数据集
        batch = multispectral_test[i]
        # 获取波段数据
        img  = batch['bands']
        # 获取掩码数据
        mask = batch['mask']
        # 获取农业指数数据
        ndvi = batch['indices']

        # 将波段数据转换为NumPy数组并去除多余维度
        im = img.cpu().numpy().squeeze()
        # 将掩码数据转换为NumPy数组并去除多余维度
        msk = mask.cpu().numpy().squeeze()
        # 将农业指数数据转换为NumPy数组并去除多余维度
        ndvi = ndvi.numpy().squeeze()

        # 将掩码数据扩展为3通道
        msk =  np.stack((msk,msk,msk)).transpose(1,2,0)
        # 将农业指数数据扩展为3通道
        ndvi = np.stack((ndvi,ndvi,ndvi)).transpose(1,2,0)

        if len(im.shape)<=2:
            # 如果波段数据维度小于等于2，则扩展为3通道
            im = np.stack((im,im,im)).transpose(1,2,0)
            # 拼接可视化图像
            vis_img = np.hstack((im,msk,ndvi))
        elif im.shape[1]==3:
            # 如果波段数据通道数为3，则直接拼接可视化图像
            vis_img = np.hstack((im,msk,ndvi))
        elif im.shape[1]>3:
            # 如果波段数据通道数大于3，则取前3个通道和第4个通道
            im1 = im[:,:,0:3]
            im2 = im[:,:,3]
            img =  np.stack((im2,im2,im2)).transpose(1,2,0)
            vis_img = np.hstack((im1,img,msk,ndvi))
        
        # 将可视化图像数据类型转换为uint8
        vis_img = (vis_img * 255).astype(np.uint8)
        # 注释掉的代码，原本用于使用OpenCV显示图像
        # cv2.imshow('', vis_img)
        # 在绘图窗口中显示可视化图像
        ax1.imshow(vis_img)
        
        # 重绘绘图窗口
        plt.draw()
        # 暂停指定时间
        plt.pause(pause)

def TEST_NDVI(root,fraction=0.5):
    """
    测试NDVI计算和可视化的函数。

    :param root: 数据集根目录
    :param fraction: 数据采样比例，默认为0.5
    """
    # 注释掉的代码，原本用于初始化数据增强操作
    #aug = augmentation()
    # 初始化数据集包装器
    multispectral_test = dataset_wrapper(root,
                                        ['esac2'],
                                        'Multispectral',
                                        bands = {'R':True,'G':True,'B':True},
                                        agro_index = {'NDVI':True}, 
                                        # 注释掉的代码，原本用于指定数据增强操作
                                        #transform = aug,
                                        fraction = fraction)

    # 创建一个绘图窗口
    fig, ax1 = plt.subplots(1, 1)
    # 开启交互模式
    plt.ion()
    # 显示绘图窗口
    plt.show()

    # 初始化NDVI数组字典
    ndvi_array = {'global':[],'pred':[],'gt':[]}

    # 创建一个绘图窗口
    fig, ax1 = plt.subplots(1, 1)
    # 开启交互模式
    plt.ion()
    # 显示绘图窗口
    plt.show()

    for i in range(len(multispectral_test)):
        # 遍历数据集
        batch = multispectral_test[i]
        # 获取波段数据
        img  = batch['bands']
        # 获取掩码数据
        mask = batch['mask']
        # 获取农业指数数据
        ndvi = batch['indices']

        # 将波段数据转换为NumPy数组并去除多余维度
        im = img.cpu().numpy().squeeze()
        # 将掩码数据转换为NumPy数组并去除多余维度
        msk = mask.cpu().numpy().squeeze()
        # 将农业指数数据转换为NumPy数组并去除多余维度
        ndvi = ndvi.numpy().squeeze()

        # 复制NDVI数据
        gt_ndvi = ndvi.copy()
        # 将掩码为0的位置的NDVI值设为0
        gt_ndvi[msk==0] = 0 

        # 将全局NDVI均值添加到数组中
        ndvi_array['global'].append(np.mean(ndvi))
        # 将掩码区域的NDVI均值添加到数组中
        ndvi_array['gt'].append(np.mean(gt_ndvi))

        # 将掩码数据扩展为3通道
        msk =  np.stack((msk,msk,msk)).transpose(1,2,0)
        # 将掩码区域的NDVI数据扩展为3通道
        gt_ndvi = np.stack((gt_ndvi,gt_ndvi,gt_ndvi)).transpose(1,2,0)
        # 将NDVI数据扩展为3通道
        ndvi = np.stack((ndvi,ndvi,ndvi)).transpose(1,2,0)
        if len(im.shape)<3:
            # 如果波段数据维度小于3，则扩展为3通道
            im = np.stack((im,im,im)).transpose(1,2,0)
        else: 
            # 调整波段数据维度顺序
            im = im.transpose(1,2,0)
   
        # 拼接可视化图像
        vis_img = np.hstack((im,msk,gt_ndvi,ndvi))

        # 将可视化图像数据类型转换为uint8
        vis_img = (vis_img * 255).astype(np.uint8)
        # 在绘图窗口中显示可视化图像
        ax1.imshow(vis_img)
        # 重绘绘图窗口
        plt.draw()
        # 暂停10秒
        plt.pause(10)

        # 打印全局NDVI均值和掩码区域的NDVI均值
        print("[INF] global %f gt %f "%(np.mean(ndvi),np.mean(gt_ndvi)))

'''
        if sensor_type == 'altum':
            self.transform = A.Compose([
                        A.HorizontalFlip(p=0.5),
                        A.GridDistortion(p=0.5),    
                        A.RandomCrop(height=120, width=120, p=0.5),  
                        A.Blur(blur_limit=7, always_apply=False, p=0.5),
                        #A.CLAHE (clip_limit=4.0, tile_grid_size=(8, 8), always_apply=False, p=0.5),
                        A.ColorJitter (brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5, always_apply=False, p=0.5),
                        A.ShiftScaleRotate(border_mode=cv2.BORDER_CONSTANT, 
                            scale_limit=0.3,
                            rotate_limit=(0, max_angle),
                            p=0.5)  
                    ], 
                    p=1
                )
'''

if __name__ == '__main__':
    # 定义数据集根目录
    root = 'E:\Dataset\greenAI\learning'
    
    # 注释掉的代码，原本用于调用TEST_FRACTION函数
    # TEST_FRACTION(root,fraction=1)
    # 注释掉的代码，原本用于调用TEST_NDVI函数
    #TEST_NDVI(root,fraction=0.5)

    # 调用TEST_PLOT_DATA函数进行数据可视化测试
    TEST_PLOT_DATA(root,fraction=0.5)