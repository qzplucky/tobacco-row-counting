"""
此脚本的主要功能是根据不同的配置参数运行训练脚本，支持交叉验证、不同网络模型、
不同传感器数据等组合的训练任务，同时会根据运行环境加载不同的参数配置。
"""
# 导入 sys 模块，用于与 Python 解释器进行交互，可获取命令行参数等系统相关信息
import sys 
# 导入 os 模块，提供与操作系统进行交互的功能，如文件路径操作、文件和目录管理等
import os

# 从自定义的 utils 包中导入 utils 模块，该模块可能包含一些通用工具函数
from utils import utils 
# 从 utils 包的 scrip_utils 模块中导入 run_script 函数，用于运行脚本
from utils.scrip_utils import run_script
# 导入 platform 模块，可获取关于运行程序的平台信息，如计算机名称等
import platform



#TRAIN = {'t1':['esac1','esac2'],
#         't2':['esac1','valdoeiro'],
#         't3':['valdoeiro','esac2']
#        }

# 定义当前使用的训练数据划分字典，键为交叉验证的轮次，值为对应轮次的训练数据集
TRAIN = {'t1':['esac','valdoeiro'],
         't2':['qtabaixo','valdoeiro'],
         't3':['qtabaixo','esac']
        }

# 定义测试数据划分字典，键为交叉验证的轮次，值为对应轮次的测试数据集
TEST = {'t1':['qtabaixo'],
        't2':['esac'],
        't3':['valdoeiro']
        }

# 定义多光谱（MS）文件列表，列出了要使用的多光谱数据类型，部分被注释可按需启用
ms_files = [
            #'all',
            'rgb',
            #'re',
            'nir'
            #'thermal',
            #'rgb_thermal',
            #'rgb_thermal_re',
            #'rgb_thermal_nir',
            #'thermal_re_nir',
            #'thermal_re',
            #'thermal_nir',
            #'rgb_re_nir',
            #'rgb_re',
            #'rgb_nir',
            #'re_nir'
        ]

# 定义高光谱（HD）文件类型，这里指定为 'rgb'
hd_files = 'rgb'

# 定义不同网络模型对应的学习率字典
LR = {'segnet':0.001,'unet_bn':0.001,'modsegnet':0.001}
# 定义不同网络模型对应的权重衰减系数字典
WD = {'segnet':0.000001,'unet_bn':0.000001,'modsegnet':0.00001}

# 定义训练重复次数，当前设置为 1
REPETITIONS = 1

# 定义要执行的训练脚本文件名
EXEC_FILE = 'train.py'
# 定义执行脚本的命令，这里指定为 'python3'
CMD = 'python3'
# 定义绘图标志，当前设置为 0，推测用于控制是否绘图
PLOT_FLAG = 0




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
'FRACTION': 0.01,
'USE_PRETRAINED': False,
'SAVE_PRETRAINED':True
}

# 定义部署参数配置字典，包含学习率、权重衰减、批次大小等超参数，与测试参数不同
DEPLOY_PARAMETERS = {
'LEARNING_RATE': 0.0001,
'WEIGHT_DECAY':  0.00001,
'BATCH_SIZE':  5,
'SHUFFLE':  True,
'MAX_EPOCH': 50,
'VAL_EPOCH': 1,
'amsgrad': True,
'TEMP_SESSION': 'temp',
'AUGMENT': True,
'FRACTION': 1,
'USE_PRETRAINED': False,
'SAVE_PRETRAINED': True
}


def UpdateSession(sessionfilepath,**arg):
    """
    根据传入的参数更新会话配置文件，并保存为临时文件，最后返回临时会话名和配置名称。

    :param sessionfilepath: 原始会话文件路径（不含扩展名）
    :param arg: 包含各种配置参数的可变关键字参数
    :return: 临时会话名和配置名称组成的元组
    """
    # 打印传入的参数，方便调试
    print(arg)
    # 构建临时会话文件的路径，使用 TEMP_SESSION 参数值拼接文件名
    temp_path = os.path.join('session',arg['TEMP_SESSION'] + '.yaml')
    # 获取交叉验证的轮次
    t = arg['cross_val']
    
    # 获取要使用的网络模型名称
    network = arg['network']
    # 根据交叉验证轮次从 TRAIN 字典中获取对应的训练数据集
    train = TRAIN[t]
    # 根据交叉验证轮次从 TEST 字典中获取对应的测试数据集
    test = TEST[t]

    # Remove temp file 
    if os.path.isfile(temp_path):
        os.remove(temp_path)
    # Load parameters from original session file 
    
    session_settings = utils.load_config(os.path.join('session', sessionfilepath + '.yaml'))
    # ===============================================================================
    # Update parameters 
    session_settings['network']['model'] = network
    # 设置 NDVI 索引标志为 False
    session_settings['network']['index']['NDVI'] = False
    # 设置是否使用预训练模型
    session_settings['network']['pretrained']['use'] = arg['USE_PRETRAINED']
    # 设置是否保存预训练模型
    session_settings['network']['pretrained']['save'] = arg['SAVE_PRETRAINED']
    # 设置预训练模型的保存路径
    session_settings['network']['pretrained']['path'] = os.path.join(sessionfilepath,t)
    # 设置最大训练轮数
    session_settings['max_epochs']= arg['MAX_EPOCH']
    # 设置验证轮次间隔
    session_settings['report_val']= arg['VAL_EPOCH'] 
    # 设置优化器的学习率
    session_settings['optimizer']['lr']= arg['LEARNING_RATE']
    # 设置优化器的权重衰减系数
    session_settings['optimizer']['w_decay']= arg['WEIGHT_DECAY']
    # 设置是否使用 amsgrad 优化算法
    session_settings['optimizer']['amsgrad']= arg['amsgrad']  
    # 设置数据加载器是否打乱数据
    session_settings['dataset']['loader']['shuffle'] = arg['SHUFFLE']
    # 设置数据加载器的批次大小
    session_settings['dataset']['loader']['batch_size'] = arg['BATCH_SIZE']  
    # 设置是否进行数据增强
    session_settings['dataset']['augment']= arg['AUGMENT'] 
    # 设置训练数据集
    session_settings['dataset']['train']= train
    # 设置测试数据集
    session_settings['dataset']['test']= test
    # 设置数据集名称（传感器类型）
    session_settings['dataset']['name'] = arg['SENSOR']
    # 设置数据使用比例
    session_settings['dataset']['fraction']= arg['FRACTION']
    # 设置保存文件的名称
    session_settings['saver']['file'] = session_settings['network']['model'] + '_' + t
    # 设置结果保存目录
    session_settings['saver']['result_dir']= os.path.join('results',arg['RUN'])
    # 设置运行名称
    session_settings['run'] = arg['RUN']


    sesson_name = '_'.join(sessionfilepath.split(os.sep))
    # 构建配置名称，包含会话名、交叉验证轮次、网络模型等信息
    name = '_'.join([sesson_name,t,network,
                                    'f:' +str(arg['FRACTION']),
                                    'a:' +str(int(arg['AUGMENT'])),
                                    'lr:'+str(arg['LEARNING_RATE']),
                                    'wd:'+str(arg['WEIGHT_DECAY'])
                                    ])
    # ===============================================================================
    # Save the new settings to temp file
    utils.save_config(temp_path,session_settings)
    # Run script 
    return(arg['TEMP_SESSION'] ,name)

if __name__ == '__main__':
    

    RUN = 'paper_____'
    
    # 获取当前计算机的名称
    pc_name = platform.node()
    # 打印当前计算机名称，作为信息提示
    print("[INFO][SCRIPT] "+ pc_name)

    # 定义学习率的取值范围列表
    LR_RANGE= [0.000001,0.00001,0.0001,0.001,0.01]
    # 定义权重衰减系数的取值范围列表
    WD_RANGE= [0.000001,0.00001,0.0001,0.001,0.01]

    if pc_name == 'tiago-lp': # Laptop (Testing)
        parameters = TEST_PARAMETERS
        print("[INFO][SCRIPT] LOADING Test Paramters")
    else: #pc_name == 'DESKTOP-5V7R599': # Desktop (deploy)
        parameters = DEPLOY_PARAMETERS 
        print("[INFO][SCRIPT] LOADING Deploy Paramters")

    # 定义要使用的网络模型列表
    networks = ['segnet','unet_bn','modsegnet']
    # 被注释掉的代码，仅使用 'segnet' 模型进行测试
    #networks = ['segnet']
    # 定义交叉验证的轮次列表
    tx = ['t1','t2','t3']

    
    t = 't1' 
    
    # 遍历不同的网络模型
    for network in networks:    
        # 循环 10 次，原代码注释中是想遍历不同学习率，实际此处循环未使用学习率范围
        for i in range(10): #for lr in LR_RANGE:
            # 被注释掉的代码，原本用于遍历不同的权重衰减系数
            #for wd in WD_RANGE:
                # 被注释掉的代码，原本用于打印当前循环的学习率
                #print("[INFO][SCRIPT] Cycle: %f"%(lr))
                # 被注释掉的代码，原本用于设置学习率和权重衰减系数
                #parameters['LEARNING_RATE'] = lr
                #parameters['WEIGHT_DECAY'] = wd
                # 定义会话根目录为 'ms'
                session_root = 'ms'
                # 设置传感器类型为 'altum'
                parameters['SENSOR'] = 'altum' 
                # 设置运行路径
                parameters['RUN'] = os.path.join(RUN,session_root)
                # 遍历多光谱文件列表
                for file in ms_files:
                    # 打印当前处理的文件名称
                    print("[INFO][SCRIPT] File: " + file)
                    # 构建原始会话文件路径
                    org_session = os.path.join(session_root,file)
                    # 调用 UpdateSession 函数更新会话配置，获取临时会话名和配置名称
                    session,name = UpdateSession(org_session, cross_val = t, network = network, **parameters)
                    # 在配置名称后添加循环索引信息
                    name = name + '_i:' + str(i)  
                    # 调用 run_script 函数运行训练脚本
                    run_script(session = session, cmd = EXEC_FILE,writer = name)

    # 被注释掉的代码，原本用于对高光谱数据进行训练
    #for i in range(1):
    #    for network in networks:    
    #    #for t in tx:
    #            parameters['LEARNING_RATE'] = LR[network]
    #            parameters['WEIGHT_DECAY'] = WD[network]
    #            session_root = 'hd'
    #            parameters['RUN'] = os.path.join(RUN,session_root)
    #            parameters['SENSOR'] = 'x7' 
    #            org_session = os.path.join(session_root,hd_files)
    #            session,name = UpdateSession(org_session, cross_val = t, network = network, **parameters) 
    #            name = name + '_i:' + str(i) 
    #            run_script(session = session, cmd = EXEC_FILE,writer = name)
