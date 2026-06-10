"""
此脚本用于对多个网络模型进行交叉验证训练。通过配置不同的训练集和测试集，
使用不同的参数组合对模型进行训练，并保存训练配置。
"""

# 导入 sys 模块，用于访问与 Python 解释器紧密相关的变量和函数
import sys 
# 导入 os 模块，提供了与操作系统进行交互的功能，比如文件和目录操作
import os

# 从 utils 包中导入 utils 模块，该模块可能包含一些通用工具函数
from utils import utils 
# 从 utils.scrip_utils 模块中导入 run_script 函数，可能用于运行脚本
from utils.scrip_utils import run_script
# 导入 platform 模块，用于获取运行程序的平台信息
import platform

# 注释掉的训练集配置，可作为历史配置参考
#TRAIN = {'t1':['esac1','esac2'],
#         't2':['esac1','valdoeiro'],
#         't3':['valdoeiro','esac2']
#        }

# 定义当前使用的训练集配置，键为交叉验证的轮次标识，值为对应训练集的数据集名称列表
TRAIN = {'t1':['esac','valdoeiro'],
         't2':['qtabaixo','valdoeiro'],
         't3':['qtabaixo','esac']
        }

# 定义测试集配置，键为交叉验证的轮次标识，值为对应测试集的数据集名称列表
TEST = {'t1':['qtabaixo'],
        't2':['esac'],
        't3':['valdoeiro']
        }

# 定义多光谱文件列表，原代码中 'nir' 后缺少逗号，会导致语法错误
ms_files = [
            'all',
            'rgb',
            're',
            'nir',  # 修正此处，添加逗号
            'thermal',
            'rgb_thermal',
            'rgb_thermal_re',
            'rgb_thermal_nir',
            'thermal_re_nir',
            'thermal_re',
            'thermal_nir',
            'rgb_re_nir',
            'rgb_re',
            'rgb_nir',
            're_nir'
        ]

# 定义高光谱文件名称
hd_files = 'rgb'

# 定义不同网络模型对应的学习率
LR = {'segnet':0.000171,'unet_bn':0.0001,'modsegnet':0.00011029}
# 定义不同网络模型对应的权重衰减系数
WD = {'segnet':0.000061268,'unet_bn':0.00004,'modsegnet':0.0006758}

# 定义交叉验证的重复次数
REPETITIONS = 1

# 定义要执行的训练脚本文件名
EXEC_FILE = 'train.py'
# 定义执行脚本的命令
CMD = 'python3'
# 定义绘图标志，0 可能表示不绘制图
PLOT_FLAG = 0

# 定义测试参数，用于在测试环境（如笔记本电脑）下训练时使用
TEST_PARAMETERS = {
'LEARNING_RATE': 0.0001,
'WEIGHT_DECAY':  0.00004,
'BATCH_SIZE':  1,
'SHUFFLE':  False,
'MAX_EPOCH': 1,
'VAL_EPOCH': 1,
'amsgrad': False,
'TEMP_SESSION': 'temp',
'AUGMENT': True,
'FRACTION': 1,
}

# 定义部署参数，用于在正式环境（如台式机）下训练时使用
DEPLOY_PARAMETERS = {
'LEARNING_RATE': 0.0001,
'WEIGHT_DECAY':  0.00004,
'BATCH_SIZE':  10,
'SHUFFLE':  True,
'MAX_EPOCH': 100,
'VAL_EPOCH': 1,
'amsgrad': True,
'TEMP_SESSION': 'temp',
'AUGMENT': True,
'FRACTION': 1,
'SET': 'T1'
}

def UpdateSession(sessionfilepath,**arg):
    """
    根据传入的参数更新会话配置文件，并保存为临时文件，最后返回临时会话名。

    :param sessionfilepath: 原始会话文件路径（不包含扩展名）
    :param arg: 包含各种训练参数的关键字参数
    :return: 临时会话名
    """

    # 打印传入的关键字参数，方便调试
    print(arg)
    # 构建临时会话文件的路径，位于 'session' 目录下，文件名由 TEMP_SESSION 参数和 '.yaml' 组成
    temp_path = os.path.join('session',arg['TEMP_SESSION'] + '.yaml')
    # 获取交叉验证的轮次标识
    t = arg['cross_val']
    
    # 获取要使用的网络模型名称
    network = arg['network']
    # 根据交叉验证轮次标识从 TRAIN 字典中获取对应的训练集
    train = TRAIN[t]
    # 根据交叉验证轮次标识从 TEST 字典中获取对应的测试集
    test = TEST[t]

    # 如果临时文件已存在，则删除该文件
    if os.path.isfile(temp_path):
        os.remove(temp_path)
    # 从原始会话文件中加载配置信息
    session_settings = utils.load_config(os.path.join('session', sessionfilepath + '.yaml'))
    # ===============================================================================
    # 更新配置参数
    # 设置网络模型名称
    session_settings['network']['model'] = network
    # 设置是否使用 NDVI 索引，此处设为 False
    session_settings['network']['index']['NDVI'] = False
    # 设置是否使用预训练模型，此处设为 True
    session_settings['network']['pretrained']['use'] = True
    # 设置最大训练轮数
    session_settings['max_epochs']= arg['MAX_EPOCH']
    # 设置验证轮次间隔
    session_settings['report_val']= arg['VAL_EPOCH'] 
    # 设置优化器的学习率，根据网络模型名称从 LR 字典中获取对应值
    session_settings['optimizer']['lr']= LR[network]
    # 设置优化器的权重衰减系数，根据网络模型名称从 WD 字典中获取对应值
    session_settings['optimizer']['w_decay']= WD[network]
    # 设置是否使用 AMSGrad 优化器
    session_settings['optimizer']['amsgrad']= arg['amsgrad']  
    # 设置数据加载时是否打乱数据顺序
    session_settings['dataset']['loader']['shuffle'] = arg['SHUFFLE']
    # 设置数据加载的批次大小
    session_settings['dataset']['loader']['batch_size'] = arg['BATCH_SIZE']  
    # 设置是否进行数据增强
    session_settings['dataset']['augment']= arg['AUGMENT'] 
    # 设置训练集
    session_settings['dataset']['train']= train
    # 设置测试集
    session_settings['dataset']['test']= test
    # 设置数据使用比例
    session_settings['dataset']['fraction']= arg['FRACTION']
    # 设置保存文件的名称，由网络模型名称和交叉验证轮次标识组成
    session_settings['saver']['file'] = session_settings['network']['model'] + '_' + t
    # 设置保存结果的目录
    session_settings['saver']['result_dir']= 'results/robustness' 
    # ===============================================================================
    # 将更新后的配置信息保存到临时文件中
    utils.save_config(temp_path,session_settings)
    # 返回临时会话名
    return(arg['TEMP_SESSION'] )

if __name__ == '__main__':

    # 获取当前运行程序的计算机名称
    pc_name = platform.node()
    # 打印计算机名称，方便确认运行环境
    print("[INFO][SCRIPT] "+ pc_name)

    # 根据计算机名称选择使用的参数配置
    if pc_name == 'tiago-lp':  # 如果是笔记本电脑（测试环境）
        parameters = TEST_PARAMETERS
        print("[INFO][SCRIPT] LOADING Test Paramters")
    else:  # 如果是其他计算机（推测为台式机，正式环境）
        parameters = DEPLOY_PARAMETERS 
        print("[INFO][SCRIPT] LOADING Deploy Paramters")

    # 定义要进行交叉验证的网络模型列表
    networks = ['segnet','unet_bn','modsegnet']
    # 定义交叉验证的轮次标识列表
    tx = ['t1','t2','t3']

    # 按重复次数进行循环
    for cnt in range(REPETITIONS):
        print("[INFO][SCRIPT] Cycle: %d"%(cnt))
        # 遍历每个网络模型
        for network in networks:    
            # 遍历每个交叉验证轮次
            for t in tx:
                # 注释掉的代码，原本用于对多光谱文件进行处理
                #ms_session_root = 'ms'
                #for file in ms_files:
                #    print("[INFO][SCRIPT] File: " + file)
                #    org_session = os.path.join(ms_session_root,file)
                #    session = UpdateSession(org_session, cross_val = t, network = network, **parameters) 
                #    run_script(session = session, cmd = EXEC_FILE,plot = PLOT_FLAG)
                # 打印当前测试的交叉验证轮次
                print("[SCRIPT] Test: " + t)
                # 构建用于记录的名称，包含高光谱、交叉验证轮次、网络模型等信息
                name = '_'.join(['hd',t,network,
                                    'f',str(parameters['FRACTION']),
                                    'a',str(parameters['AUGMENT']),
                                    'lr',str(parameters['LEARNING_RATE']),
                                    'wd',str(parameters['WEIGHT_DECAY'])
                                    ])
                # 定义高光谱会话的根目录
                hd_session_root =  'hd'
                # 构建原始会话文件的路径
                org_session = os.path.join(hd_session_root,hd_files)
                # 调用 UpdateSession 函数更新会话配置文件，并获取临时会话名
                session = UpdateSession(org_session, cross_val = t, network = network, **parameters) 
                # 调用 run_script 函数运行训练脚本
                run_script(session = session, cmd = EXEC_FILE,writer = name)
