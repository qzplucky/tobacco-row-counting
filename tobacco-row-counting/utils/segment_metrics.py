'''
Author: Tiago Barros

This module implements metrics for  the evaluation algorithms.

Adapted from https://github.com/sjyk/python-segmentation-benchmark/blob/master/evaluation/Metrics.py

References:
 - https://www.jeremyjordan.me/semantic-segmentation/ 
 - https://ilmonteux.github.io/2019/05/10/segmentation-metrics.html
 - https://towardsdatascience.com/metrics-to-evaluate-your-semantic-segmentation-model-6bcb99639aa2

Log: 
18/05/2021 | Creation 
'''

# 导入NumPy库，用于数值计算和数组操作
import numpy as np
# 从torch库中导入nn模块，提供神经网络相关的类和函数
from torch import nn
# 导入PyTorch库，用于深度学习相关操作
import torch
# 从sklearn.metrics模块中导入f1_score函数，用于计算F1分数
from sklearn.metrics import f1_score

def iou_coef(trueArray, predArray, smooth=0.1):
    '''
    Compute intersection over union 
    Param: 
     - trueArray: numpy n x m
     - predArray: numpy n x m 
     - smooth: 平滑因子，防止分母为零
    
    Return:
     - value [0,1]  IoU值，范围在0到1之间  
    '''
    # 定义需要求和的轴，对应高度(H)和宽度(W)维度
    axis = (2, 3)
    # 计算真实标签和预测结果的逐元素乘积的绝对值，并在指定轴上求和，得到交集面积
    intersection = np.sum(np.abs(trueArray * predArray), axis=axis)
    # 分别计算真实标签和预测结果在指定轴上的和，再减去交集面积，得到并集面积
    union = (np.sum(trueArray, axis=axis) + np.sum(predArray, axis=axis)) - intersection
    # 计算IoU值，添加平滑因子防止分母为零，并求平均值
    iou = np.mean((intersection + smooth) / (union + smooth))
    # 打印计算得到的IoU值
    print(iou)
    # 返回计算得到的IoU值
    return iou

def metrics_np(y_true, y_pred, metric_name,
               metric_type='standard', drop_last=True, mean_per_class=False, verbose=False):
    """
    Compute mean metrics of two segmentation masks, via numpy.

    IoU(A,B) = |A & B| / (| A U B|)
    Dice(A,B) = 2*|A & B| / (|A| + |B|)

    Args:
        y_true: true masks, one-hot encoded.  真实掩码，采用one-hot编码
        y_pred: predicted masks, either softmax outputs, or one-hot encoded.  预测掩码，可以是softmax输出或one-hot编码
        metric_name: metric to be computed, either 'iou' or 'dice'.  要计算的指标，可选 'iou' 或 'dice'
        metric_type: one of 'standard' (default), 'soft', 'naive'.
          In the standard version, y_pred is one-hot encoded and the mean
          is taken only over classes that are present (in y_true or y_pred).
          The 'soft' version of the metrics are computed without one-hot
          encoding y_pred.
          The 'naive' version return mean metrics where absent classes contribute
          to the class mean as 1.0 (instead of being dropped from the mean).
          指标类型，可选 'standard'（默认）、'soft'、'naive'。
          'standard' 版本会对 y_pred 进行 one-hot 编码，且只对存在的类别求均值；
          'soft' 版本不进行 one-hot 编码计算指标；
          'naive' 版本中，不存在的类别按 1.0 参与类别均值计算
        drop_last = True: boolean flag to drop last class (usually reserved
          for background class in semantic segmentation)
          布尔标志，用于丢弃最后一个类别（通常在语义分割中为背景类）
        mean_per_class = False: return mean along batch axis for each class.
          是否返回每个类别的指标在批次维度上的均值
        verbose = False: print intermediate results such as intersection, union
          (as number of pixels).
          是否打印中间结果，如交集、并集的像素数量

    Returns:
        IoU/Dice of y_true and y_pred, as a float, unless mean_per_class == True
          in which case it returns the per-class metric, averaged over the batch.
        返回 y_true 和 y_pred 的 IoU 或 Dice 指标值（浮点数），
        若 mean_per_class 为 True，则返回每个类别在批次上的平均指标
    Inputs are B*W*H*N tensors, with
        B = batch size,
        W = width,
        H = height,
        N = number of classes
    输入为 B*W*H*N 的张量，其中 B 是批次大小，W 是宽度，H 是高度，N 是类别数
    """
    # 断言检查真实掩码和预测掩码的形状是否相同，若不同则抛出异常
    assert y_true.shape == y_pred.shape, 'Input masks should be same shape, instead are {}, {}'.format(y_true.shape, y_pred.shape)
    # 断言检查输入张量的维度是否为 4，若不是则抛出异常
    assert len(y_pred.shape) == 4, 'Inputs should be B*W*H*N tensors, instead have shape {}'.format(y_pred.shape)

    # 判断指标类型是否为 'soft'
    flag_soft = (metric_type == 'soft')
    # 判断指标类型是否为 'naive'
    flag_naive_mean = (metric_type == 'naive')

    # 获取类别数量
    num_classes = y_pred.shape[-1]
    # 如果类别数量大于 1 且 drop_last 为 True，则丢弃最后一个类别
    drop_last = drop_last and num_classes > 1

    if not flag_soft:
        if num_classes > 1:
            # 对多类别情况，将 y_pred 和 y_true 转换为 one-hot 编码
            y_pred = np.array([np.argmax(y_pred, axis=-1) == i for i in range(num_classes)]).transpose(1, 2, 3, 0)
            y_true = np.array([np.argmax(y_true, axis=-1) == i for i in range(num_classes)]).transpose(1, 2, 3, 0)
        else:
            # 单类别情况，将预测结果和真实标签转换为 0-1 二值数组
            y_pred = (y_pred > 0).astype(int)
            y_true = (y_true > 0).astype(int)

    # 定义需要求和的轴，对应宽度(W)和高度(H)维度
    axes = (1, 2)
    # 计算预测结果和真实标签的逐元素乘积的绝对值，并在指定轴上求和，得到交集面积
    intersection = np.sum(np.abs(y_pred * y_true), axis=axes)
    # 分别计算真实标签和预测结果在指定轴上的和，得到两者的面积和
    mask_sum = np.sum(np.abs(y_true), axis=axes) + np.sum(np.abs(y_pred), axis=axes)
    # 用面积和减去交集面积，得到并集面积
    union = mask_sum - intersection

    if verbose:
        # 若开启详细输出，打印交集、逻辑与交集、并集、逻辑或并集的结果
        print('intersection (pred*true), intersection (pred&true), union (pred+true-inters), union (pred|true)')
        print(intersection, np.sum(np.logical_and(y_pred, y_true), axis=axes), union, np.sum(np.logical_or(y_pred, y_true), axis=axes))

    # 定义平滑因子，防止分母为零
    smooth = .001
    # 计算 IoU 值，添加平滑因子防止分母为零
    iou = (intersection + smooth) / (union + smooth)
    # 计算 Dice 系数，添加平滑因子防止分母为零
    dice = 2 * (intersection + smooth) / (mask_sum + smooth)

    # 根据 metric_name 选择要返回的指标
    metric = {'iou': iou, 'dice': dice}[metric_name]

    # 定义掩码，当并集面积为 0 时对应位置为 0，否则为 1
    mask = np.not_equal(union, 0).astype(int)

    if drop_last:
        # 若需要丢弃最后一个类别，对指标和掩码进行切片操作
        metric = metric[:, :-1]
        mask = mask[:, :-1]

    # 返回均值指标，剩余的轴为 (batch, classes)
    if mean_per_class:
        if flag_naive_mean:
            # 若为 'naive' 类型且按类别求均值，直接对指标在批次维度上求均值
            return np.mean(metric, axis=0)
        else:
            # 否则，只对存在的类别求均值，添加平滑因子防止分母为零
            return (np.sum(metric * mask, axis=0) + smooth) / (np.sum(mask, axis=0) + smooth)
    else:
        if flag_naive_mean:
            # 若为 'naive' 类型且不求类别均值，直接对指标求全局均值
            return np.mean(metric)
        else:
            # 否则，只对存在的类别求均值
            class_count = np.sum(mask, axis=0)
            return np.mean(np.sum(metric * mask, axis=0)[class_count != 0] / (class_count[class_count != 0]))

def mean_iou_np(y_true, y_pred, **kwargs):
    """
    Compute mean Intersection over Union of two segmentation masks, via numpy.

    Calls metrics_np(y_true, y_pred, metric_name='iou'), see there for allowed kwargs.
    通过 NumPy 计算两个分割掩码的平均 IoU。
    调用 metrics_np(y_true, y_pred, metric_name='iou')，允许的关键字参数见该函数
    """
    return metrics_np(y_true, y_pred, metric_name='iou', **kwargs)

def mean_dice_np(y_true, y_pred, **kwargs):
    """
    Compute mean Dice coefficient of two segmentation masks, via numpy.

    Calls metrics_np(y_true, y_pred, metric_name='dice'), see there for allowed kwargs.
    通过 NumPy 计算两个分割掩码的平均 Dice 系数。
    调用 metrics_np(y_true, y_pred, metric_name='dice')，允许的关键字参数见该函数
    """
    return metrics_np(y_true, y_pred, metric_name='dice', **kwargs)

def logit2label(pred, thresh):
    # 检查输入是否为 PyTorch 张量，若不是则抛出异常
    if not torch.is_tensor(pred):
        raise ValueError
    # 对输入张量应用 sigmoid 函数，将其转换为概率值，然后从计算图中分离并转换为 NumPy 数组
    norm_array = torch.sigmoid(pred).detach().cpu().numpy()
    # 将概率值与阈值比较，大于等于阈值的设为 1，小于的设为 0，转换为 uint8 类型
    predict = (norm_array >= thresh).astype(np.uint8)
    return predict

class compute_scores():
    def __init__(self, thres=0.5):
        # 初始化存储每个 epoch 预测结果的列表
        self.epoch_predict = []
        # 初始化存储每个 epoch 真实标签的列表
        self.epoch_targets = []
        # 初始化阈值
        self.thres = thres

    def update_from_torch(self, target, predict):
        # 若预测结果不是 NumPy 数组，将其从 GPU 转移到 CPU 并转换为 NumPy 数组
        if not isinstance(predict, np.ndarray):
            predict = predict.data.cpu().numpy()
        # 若真实标签不是 NumPy 数组，将其从 GPU 转移到 CPU 并转换为 uint8 类型的 NumPy 数组
        if not isinstance(target, np.ndarray):
            target = target.data.cpu().numpy().astype(np.uint8)
        # 将预测结果和真实标签展平
        predict = predict.flatten()
        target = target.flatten()
        # 将展平后的预测结果和真实标签添加到对应的列表中
        self.epoch_predict.append(predict)
        self.epoch_targets.append(target)
        # 计算当前批次的 F1 分数并返回
        return f1_score(target, predict)

    def get_f1(self):
        # 将存储的所有预测结果拼接成一个数组
        predicts = np.concatenate(self.epoch_predict)
        # 将存储的所有真实标签拼接成一个数组
        targets = np.concatenate(self.epoch_targets)
        # 计算所有预测结果和真实标签的 F1 分数并返回
        return f1_score(targets, predicts)
