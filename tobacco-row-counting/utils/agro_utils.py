# 导入 NumPy 库，NumPy 是 Python 中用于科学计算的基础库，提供了多维数组对象和各种数学函数，
# 这里主要用于处理多维数组形式的光谱数据
import numpy as np

def NDVI(nir,red):
    '''
    # https://eos.com/make-an-analysis/ndvi/ 
    Inputs: nxm numpy arrays
        NIR – reflection in the near-infrared spectrum
        RED – reflection in the red range of the spectrum
    '''
    # 计算归一化植被指数（NDVI）的分子部分，即近红外波段（nir）减去红波段（red）
    # 这里利用了 NumPy 数组的广播特性，可以直接对两个相同形状的数组进行减法运算
    num = nir-red 
    # 计算 NDVI 的分母部分，即近红外波段（nir）加上红波段（red）
    dom = nir+red 
    # 使用 np.divide 函数计算分子除以分母的结果，得到 NDVI 值
    # np.divide 会处理数组元素级别的除法运算
    ndvi = np.divide(num,dom)
    # 处理 NDVI 数组中的 NaN（Not a Number）值，将其替换为 0
    # np.isnan 函数用于判断数组中的元素是否为 NaN，返回一个布尔型数组
    # 通过布尔索引将 NaN 值对应的位置赋值为 0
    ndvi[np.isnan(ndvi)]=0 # Clean array with nan
    
    # 返回计算得到的 NDVI 数组
    return(ndvi)

