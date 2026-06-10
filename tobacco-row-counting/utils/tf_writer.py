
# 导入 argparse 模块，用于解析命令行参数。不过在当前文件中未实际使用该模块
import argparse
# 从 torch.utils 导入 tensorboard 模块，用于记录训练过程中的数据到 TensorBoard
from torch.utils import tensorboard
# 导入 numpy 库，用于处理数值计算和数组操作
import numpy as np
# 从 PIL 库导入 Image 模块，用于处理图像
from PIL import Image
# 导入 PyTorch 库，用于深度学习相关操作
import torch
# 导入 torchvision 库，提供计算机视觉任务的工具和数据集
import torchvision
# 从 torchvision 导入 transforms 模块，用于图像的变换操作
from torchvision import transforms
# 再次导入 PyTorch 库，这里属于重复导入，可移除
import torch


def mask_array2PIL(array):
    """
    将输入的数组转换为 PIL 图像，常用于将掩码数组转换为适合保存或可视化的图像格式。

    :param array: 输入的掩码数组
    :return: 转换后的 PIL 图像
    """
    # 对输入数组进行挤压操作，去除维度为 1 的维度，然后乘以 255 并转换为 uint8 类型
    array_ = (array.squeeze()*255).astype(np.uint8)
    # 将处理后的数组转换为 PIL 图像，并将图像模式转换为 'P'（8 位调色板模式）
    new_mask = Image.fromarray(array_.astype(np.uint8)).convert('P')
    return new_mask


# 定义一个图像变换组合，将输入数据转换为张量
viz_transform = transforms.Compose([
            transforms.ToTensor()])

# 定义一个图像变换组合，将张量转换为 PIL 图像
restore_transform = transforms.Compose([
            transforms.ToPILImage()])

def build_tb_frame(img,mask,pred):
    """
    构建用于 TensorBoard 可视化的图像帧，将输入图像、掩码和预测结果组合起来。

    :param img: 输入的图像，可能是 PyTorch 张量
    :param mask: 真实的掩码，可能是 PyTorch 张量或 NumPy 数组
    :param pred: 模型的预测结果，可能是 PyTorch 张量或 NumPy 数组
    :return: 组合好的图像张量，可用于 TensorBoard 可视化
    """
    # 如果 mask 不是 NumPy 数组，将其从 GPU 移动到 CPU 并转换为 NumPy 数组
    if not isinstance(mask,np.ndarray):
      mask = mask.data.cpu().numpy()
    # 如果 pred 不是 NumPy 数组，将其从 GPU 移动到 CPU 并转换为 NumPy 数组
    if not isinstance(pred,np.ndarray):
      pred = pred.data.cpu().numpy()

    # 将图像、掩码和预测结果按元素配对，每个元素都是一个列表，包含图像、掩码和预测结果
    val_visual = [[i.data.cpu(), j, k] for i, j, k in zip(img, mask, pred)]
    # 初始化一个空列表，用于存储处理后的图像
    val_img = []
    # 遍历配对好的图像、掩码和预测结果
    for imgs in val_visual:
        # 对每个元素进行判断，如果是 PyTorch 张量且维度为 3，则使用 restore_transform 转换为 PIL 图像；
        # 否则，使用 mask_array2PIL 函数转换为 PIL 图像
        imgs = [restore_transform(i) if (isinstance(i, torch.Tensor) and len(i.shape) == 3) 
                    else mask_array2PIL(i) for i in imgs]
        # 将所有图像的模式转换为 'RGB'
        imgs = [i.convert('RGB') for i in imgs]
        # 使用 viz_transform 将所有图像转换为张量
        imgs = [viz_transform(i) for i in imgs]
        # 将处理后的图像添加到 val_img 列表中
        val_img.extend(imgs)
    # 沿着第 0 维将所有图像张量堆叠起来
    val_img = torch.stack(val_img, 0)
    # 使用 torchvision.utils.make_grid 函数将图像张量拼接成网格图像，
    # nrow 参数指定每行的图像数量，padding 参数指定图像之间的填充像素数
    val_img = torchvision.utils.make_grid(val_img.cpu(),nrow=val_img.size(0)//len(val_visual),padding=5)

    return val_img
  

class writer():
    """
    定义一个用于向 TensorBoard 写入数据的类，支持写入标量、图像等信息。
    """
    def __init__(self,name,mode='train'):
        """
        初始化 writer 类的实例。

        :param name: TensorBoard 日志文件的名称或路径
        :param mode: 数据的模式，默认为 'train'，用于区分不同阶段的数据
        """
        # 创建一个 SummaryWriter 实例，用于将数据写入 TensorBoard
        self.writer = tensorboard.SummaryWriter(name)
        # 注释掉的代码，原本可能用于创建另一个 SummaryWriter 实例，此处未使用
        #writer = SummaryWriter(log_dir='log',comment = saver_handler.get_result_file() )
        # 初始化写入步骤计数器
        self.wrt_step = 0
        # 记录当前数据的模式
        self.mode = mode

    def _add_scalar(self,metric,value,step,mode):
        """
        向 TensorBoard 写入标量数据的辅助方法。

        :param metric: 指标名称，如 'loss'、'f1' 等
        :param value: 指标的值
        :param step: 当前的训练步骤
        :param mode: 数据的模式，如 'train'、'test' 等
        """
        # 检查传入的 mode 是否在初始化的 mode 中，如果不在则抛出 NameError 异常
        if not mode in self.mode:
            raise NameError(mode)
        # 使用 SummaryWriter 的 add_scalar 方法将标量数据写入 TensorBoard，
        # 格式为 '{mode}/{metric}'
        self.writer.add_scalar(f'{mode}/{metric}', value, step)

    def add_loss(self,value,step,mode):
        """
        向 TensorBoard 写入损失值。

        :param value: 损失值
        :param step: 当前的训练步骤
        :param mode: 数据的模式，如 'train'、'test' 等
        """
        # 调用 _add_scalar 方法，将损失值写入 TensorBoard
        self._add_scalar('loss',value,step,mode=mode)
  
    def add_f1(self,value,step,mode='train'):
        """
        向 TensorBoard 写入 F1 分数。

        :param value: F1 分数值
        :param step: 当前的训练步骤
        :param mode: 数据的模式，默认为 'train'
        """
        # 调用 _add_scalar 方法，将 F1 分数写入 TensorBoard
        self._add_scalar('f1',value,step,mode=mode)
  
    def add_orthomask(self,value,step,mode='train'):
        """
        向 TensorBoard 写入正交掩码图像。

        :param value: 正交掩码图像数据
        :param step: 当前的训练步骤
        :param mode: 数据的模式，默认为 'train'
        """
        # 使用 viz_transform 将输入的图像数据转换为张量
        value_tensor = viz_transform(value)
        # 注释掉的代码，原本可能是错误的调用方式，此处未使用
        #self.add_image(f'{mode}/ortho',step,value)
        # 使用 SummaryWriter 的 add_image 方法将图像数据写入 TensorBoard
        self.writer.add_image(f'{mode}/ortho', value_tensor, step)


    def add_image(self,img_frame,step,mode='train'):
        """
        向 TensorBoard 写入图像帧。

        :param img_frame: 图像帧数据
        :param step: 当前的训练步骤
        :param mode: 数据的模式，默认为 'train'
        """
        # 检查传入的 mode 是否在初始化的 mode 中，如果不在则抛出 NameError 异常
        if not mode in self.mode:
            raise NameError(mode)
        # 使用 SummaryWriter 的 add_image 方法将图像帧数据写入 TensorBoard
        self.writer.add_image(f'{mode}/inputs_targets_predictions', img_frame, step)
