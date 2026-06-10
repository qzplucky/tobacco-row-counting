'''
https://gis.stackexchange.com/questions/57005/python-gdal-write-new-raster-using-projection-from-old
该链接可能与代码中涉及的栅格数据处理相关，作为参考资料
'''

# 导入 yaml 库，用于处理 YAML 格式的文件
import yaml
# 导入 os 库，提供与操作系统进行交互的功能，如文件和目录操作
import os
# 导入 rasterio 库，用于处理地理空间栅格数据
import rasterio
# 导入 numpy 库，用于处理多维数组和矩阵，提供高效的数值计算功能
import numpy as np
# 从 tifffile 库中导入 tifffile 模块，用于读写 TIFF 图像文件
from tifffile import tifffile
# 从 tqdm 库中导入 tqdm 模块，用于在循环中显示进度条
from tqdm import tqdm 
# 从 PIL 库中导入 Image 模块，用于处理图像文件
from PIL import Image 

# 定义全局常量 NO_DATA，值为 9999，可能用于表示栅格数据中的无数据值
NO_DATA = 9999

def parse_name(file):
    """
    解析文件名，从文件名中提取高度和宽度信息。

    :param file: 文件名，格式为高度和宽度用下划线连接，例如 '100_200'
    :return: 元组，包含从文件名中提取的高度和宽度的整数值
    """
    # 使用下划线分割文件名
    h, w = file.split('_')
    # 将分割后的字符串转换为整数并返回
    return(int(h), int(w))

def _rebuild_ortho_mask_from_mem(prediction, theight, twidth):
    """
    从内存中的预测结果重建正射影像掩码。

    :param prediction: 预测结果列表，列表中的每个元素是一个字典，包含 'mask'（预测掩码）和 'name'（文件名）
    :param theight: 重建后掩码的目标高度
    :param twidth: 重建后掩码的目标宽度
    :return: 重建后的正射影像掩码，为一个二维的 numpy 数组
    """
    # 初始化一个全零的 numpy 数组，用于存储重建后的掩码，数据类型为 uint8
    raster_mask = np.zeros((theight, twidth), dtype=np.uint8)
    
    # bar = progressbar.ProgressBar(max_value=len(prediction)) 
    # 遍历预测结果列表，同时获取索引和预测结果字典
    for i, (pred_mask_dict) in enumerate(prediction):
        # 从预测结果字典中获取预测掩码
        pred_mask = pred_mask_dict['mask']
        # 从预测结果字典中获取文件名
        name = pred_mask_dict['name']
        
        #print(name)
        # 调用 parse_name 函数解析文件名，获取预测掩码的高度和宽度偏移量
        ph, pw = parse_name(name)

        # 如果预测掩码的维度大于 2，使用 squeeze 函数去除维度为 1 的轴
        if len(pred_mask.shape) > 2:
            pred_mask = pred_mask.squeeze()
        
        # 获取预测掩码的高度和宽度
        h, w = pred_mask.shape
        # 计算预测掩码在重建后掩码中的位置范围
        lh, hh, lw, hw = ph, ph + h, pw, pw + w
        # 将预测掩码填充到重建后掩码的对应位置
        raster_mask[lh:hh, lw:hw] = pred_mask
        
    # 返回重建后的正射影像掩码
    return(raster_mask)

def rebuild_ortho(prediction_masks, dest_dir, file, save=True):
    """
    从预测掩码重建正射影像，并可选择将结果保存为 PNG 文件。

    :param prediction_masks: 预测掩码列表，传递给 _rebuild_ortho_mask_from_mem 函数
    :param dest_dir: 保存结果的目标目录
    :param file: 保存文件的名称（不包含扩展名）
    :param save: 布尔值，指示是否保存重建后的正射影像，默认为 True
    :return: 重建后的正射影像掩码，为一个二维的 numpy 数组
    """
    # 检查目标目录是否存在，如果不存在则创建该目录
    if not os.path.isdir(dest_dir):
        os.makedirs(dest_dir)

    # 拼接保存文件的完整路径，添加 .png 扩展名
    file_name = os.path.join(dest_dir, file + '.png')
    # 调用 _rebuild_ortho_mask_from_mem 函数重建正射影像掩码，目标高度为 23500，宽度为 22400
    ortho_mask = _rebuild_ortho_mask_from_mem(prediction_masks, 23500, 22400)
    if save:
        # 如果需要保存，将重建后的掩码乘以 255 并转换为 uint8 类型
        img_pred_mask = (ortho_mask * 255).astype(np.uint8)
        # 将 numpy 数组转换为 PIL 图像对象
        image = Image.fromarray(img_pred_mask)
        # 将图像转换为 RGB 模式
        image.convert('RGB')
        # 将图像保存到指定路径
        image.save(file_name)
    # 返回重建后的正射影像掩码
    return(ortho_mask)

def save_sub_tiff(input, target_height, target_width, dest_path):
    """
    将输入数组分割成指定大小的子数组，并保存为 TIFF 文件。

    :param input: 输入的 numpy 数组，维度为 [height, width, bands]
    :param target_height: 子数组的高度
    :param target_width: 子数组的宽度
    :param dest_path: 保存子数组的目标路径
    :return: 生成的图像文件数量
    """
    # 获取输入数组的波段数
    bands = input.shape[2]
    # 获取输入数组的高度
    height = input.shape[0]
    # 获取输入数组的宽度
    width = input.shape[1]

    # 检查波段数是否大于高度或宽度，如果是则打印错误信息并返回 0
    if bands > height or bands > width:
        print("[ERROR] band dim > than height or > than width")
        return(0)

    # 打印输入数组的高度、宽度和波段数信息
    print("H:%d W:%d B:%d" % (height, width, bands))
    
    # 生成高度方向上的分割点列表
    h_array = list(range(0, height, target_height))
    # 生成宽度方向上的分割点列表
    w_array = list(range(0, width, target_width))

    # 获取高度方向上分割点的数量
    h_array_len = len(h_array)
    # 获取宽度方向上分割点的数量
    w_array_len = len(w_array)

    # 遍历高度方向上的分割点，使用 tqdm 显示进度条
    for i in tqdm(range(0, h_array_len - 1)):
        # reset width counter 
        # 遍历宽度方向上的分割点
        for j in range(0, w_array_len - 1):
            # 拼接子图像的文件名和完整路径，文件名格式为高度和宽度用下划线连接，扩展名为 .tiff
            img_path = os.path.join(dest_path, "%05d_%05d.tiff" % (h_array[i], w_array[j]))
            # 从输入数组中裁剪出子数组
            sub_array = input[h_array[i]:h_array[i + 1], w_array[j]:w_array[j + 1], :]
            # 将子数组保存为 TIFF 文件
            tifffile.imsave(img_path, sub_array)

    # 计算生成的图像文件数量
    n_images_saved = h_array_len * w_array_len
    # 返回生成的图像文件数量
    return(n_images_saved)





