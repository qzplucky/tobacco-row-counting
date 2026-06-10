'''
Author: Tiago 

Reference: 
 - Several pytorch implementations of segmentation Networks  https://github.com/meetshah1995/pytorch-semseg
'''

# 从 networks 包中导入 unet_bn 模块，用于后续构建 UNet 带批归一化的模型
from networks import unet_bn 
# 注释掉的导入语句，若取消注释可从 networks 包导入 MFNet 模块
#from networks import MFNet
# 从 networks 包中导入 segnet 模块，用于构建 SegNet 模型
from networks import segnet
# 从 networks 包中导入 modsegnet 模块，用于构建改进版的 SegNet 模型
from networks import modsegnet
# 注释掉的导入语句，若取消注释可从 networks.fcn 模块导入 FCN 模型
#from networks.fcn import fcn32s, fcn8s
# 导入 PyTorch 的 nn.init 模块，该模块提供了多种初始化权重的方法
import torch.nn.init as init
# 导入 PyTorch 的神经网络模块，提供了构建神经网络的基础类和函数
import torch.nn as nn
# 导入 PyTorch 库，用于深度学习相关操作
import torch
# 导入 shutil 模块，提供了高级的文件和目录操作功能
import shutil
# 导入 os 模块，提供了与操作系统进行交互的功能，用于文件路径操作等
import os
# 导入 NumPy 库，用于数值计算和数组操作
import numpy as np
from networks import deeplabv3plus

class OrthoSeg(nn.Module):
    """
    定义一个名为 OrthoSeg 的自定义神经网络类，继承自 nn.Module，用于执行图像分割任务。
    该类可根据配置选择不同的分割模型。
    """
    def __init__(self, param, image_shape, channels, drop_rate = 0.5):
        """
        初始化 OrthoSeg 类的实例。

        :param param: 包含模型配置信息的字典，如模型名称、预训练相关配置等。
        :param image_shape: 输入图像的形状，通常为 (height, width)。
        :param channels: 输入图像的通道数。
        :param drop_rate: 丢弃率，用于部分模型的 Dropout 层，默认值为 0.5。
        """
        # 调用父类 nn.Module 的构造函数
        super(OrthoSeg, self).__init__()
        
        # 以下代码被注释掉，若取消注释可获取预训练模型的使用标志、路径和文件名
        #self.use_pretrained_model = param['pretrained']['use']
        #self.pretrained_path = param['pretrained']['path']
        #self.pretrained_file = param['pretrained']['file']
        
        # 以下代码被注释掉，若取消注释可从 param 中获取输入图像的形状
        # image_shape = param['input_shape']
        # 将图像形状和通道数组合成一个 NumPy 数组，不过该数组在后续代码未使用
        shape = np.array([image_shape[0], image_shape[1], channels])
        # 从 param 中获取要使用的分割模型名称
        seg_name = param['model']

        # 根据模型名称选择对应的分割模型进行初始化
        if seg_name == 'segnet':
            # 初始化 SegNet 模型，设置类别数为 1，初始特征数为输入通道数，指定丢弃率
            self.model = segnet.SegNet(num_classes=1, n_init_features=channels, drop_rate=drop_rate)
        elif seg_name == 'unet_bn':
            # 初始化带批归一化的 UNet 模型，设置输出通道数为 1，输入通道数为指定值
            self.model = unet_bn.UNET(out_channels=1, in_channels=channels) # UNet has no dropout
        elif seg_name == 'modsegnet':
            # 初始化改进版的 SegNet 模型，设置类别数为 1，初始特征数为输入通道数，指定丢弃率
            self.model = modsegnet.ModSegNet(num_classes=1, n_init_features=channels, drop_rate=drop_rate)
        elif seg_name == 'deeplabv3plus_resnet50':
            # 可从 yaml 读取一些可选参数；没有就用默认
            output_stride = param.get('output_stride', 16)
            backbone_pretrained = param.get('backbone_pretrained', False)
            dropout = param.get('drop_rate', 0.1)  # 你原有 drop_rate=0.5 太大，建议 deeplab 用 0.1
            self.model = deeplabv3plus.DeepLabV3Plus(
                in_channels=channels,
                num_classes=1,
                output_stride=output_stride,
                backbone_pretrained=backbone_pretrained,
                dropout=dropout
            )

        else:
            # 若模型名称不匹配上述任何一种，抛出 NameError 异常
            raise NameError 

        # 以下代码被注释掉，若取消注释可调用权重初始化方法
        self.apply_init_weights()

    def forward(self, x):
        """
        定义模型的前向传播过程。

        :param x: 输入的张量，通常是图像数据。
        :return: 模型的输出结果。
        """
        # 以下代码被注释掉，若取消注释可对输入数据进行归一化操作
        # x = self.norm(x)
        # 将输入数据传入初始化好的模型进行计算
        y = self.model(x)
        return y

    def load_pretrained(self, path):
        """
        加载预训练模型的权重。

        :param path: 预训练模型权重文件的路径。
        """
        # 从指定路径加载模型权重并加载到当前模型中
        self.model.load_state_dict(torch.load(path))

    def apply_init_weights(self):
        """
        对模型应用自定义的权重初始化方法。
        """
        # 参考链接，提供了权重初始化相关的资料
        #  https://github.com/GitHub-HongweiZhang/prediction-flow/blob/master/prediction_flow/pytorch/utils.py
        # 以下代码被注释掉，可能是开发过程中遗留
        model = self.model

        # 对模型的每个子模块递归调用 weights_init 函数进行权重初始化
        self.model.apply(weights_init)

    def save(self, name):
        """
        保存当前模型。

        :param name: 保存模型的文件名。
        Reference: 
        https://pytorch.org/tutorials/beginner/saving_loading_models.html
        """
        # 此代码中 self.pretrained_path 未定义，会报错。若要使用需取消注释初始化代码
        model_name = os.path.join(self.pretrained_path, name)
        # 将当前模型保存到指定路径
        torch.save(self.model, model_name)

def weights_init(model):
    """
    定义权重初始化函数，根据模块类型对模型的权重和偏置进行初始化。

    :param model: 要进行权重初始化的模块。
    """
    # 计算 ReLU 激活函数的增益值
    gain = init.calculate_gain('relu')

    if isinstance(model, nn.Linear):
        # 如果模块是全连接层
        if model.weight is not None:
            # 若权重不为空，使用 Kaiming 均匀分布初始化权重
            init.kaiming_uniform_(model.weight.data)
        if model.bias is not None:
            # 若偏置不为空，使用 Xavier 均匀分布初始化偏置，并传入增益值
            #init.normal_(model.bias.data)
            init.xavier_uniform_(model.bias.data, gain)
    elif isinstance(model, nn.BatchNorm1d):
        # 如果模块是一维批归一化层
        if model.weight is not None:
            # 若权重不为空，使用 Kaiming 均匀分布初始化权重，指定激活函数为 PReLU
            #init.normal_(model.weight.data, mean=1, std=0.02)
            init.kaiming_uniform_(model.weight.data, a=0, mode='fan_in', nonlinearity='relu')
            #init.xavier_uniform_(model.weight.data,gain)
        if model.bias is not None:
            # 若偏置不为空，将偏置初始化为 0
            init.constant_(model.bias.data, 0)
    elif isinstance(model, nn.BatchNorm2d):
        # 如果模块是二维批归一化层
        if model.weight is not None:
            # 若权重不为空，使用正态分布初始化权重，均值为 0，标准差为 1
            init.normal_(model.weight.data, mean=0, std=1)
            #init.kaiming_uniform_(model.weight.data, a=0, mode='fan_in', nonlinearity='relu')
            #init.xavier_uniform_(model.weight.data,gain)
        if model.bias is not None:
            # 若偏置不为空，将偏置初始化为 0
            init.constant_(model.bias.data, 0)
    elif isinstance(model, nn.BatchNorm3d):
        # 如果模块是三维批归一化层
        if model.weight is not None:
            # 若权重不为空，使用 Kaiming 均匀分布初始化权重，指定激活函数为 PReLU
            #init.normal_(model.weight.data, mean=1, std=0.02)
            init.kaiming_uniform_(model.weight.data, a=0, mode='fan_in', nonlinearity='relu')
            #init.xavier_uniform_(model.weight.data,gain)
        if model.bias is not None:
            # 若偏置不为空，将偏置初始化为 0
            init.constant_(model.bias.data, 0)
    elif isinstance(model, nn.Conv2d):
        # 如果模块是二维卷积层
        if model.weight is not None:
            # 若权重不为空，使用 Kaiming 均匀分布初始化权重，指定激活函数为 PReLU
            #init.normal_(model.weight.data, mean=1, std=0.02)
            #init.xavier_uniform_(model.weight.data,gain)
            init.kaiming_uniform_(model.weight.data, a=0, mode='fan_in', nonlinearity='relu')
        if model.bias is not None:
            # 若偏置不为空，将偏置初始化为 0
            init.constant_(model.bias.data, 0)
    else: 
        # 若模块不属于上述类型，不进行任何操作
        pass