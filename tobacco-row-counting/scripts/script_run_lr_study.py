# 导入 sys 模块，该模块提供了一些变量和函数，用于操作 Python 解释器运行时的环境
import sys 
# 导入 os 模块，该模块提供了一种方便的使用操作系统相关功能的方法，如文件路径操作、环境变量等
import os

# 从 utils 包中导入 utils 模块，一般用于存放通用工具函数
from utils import utils 
# 从 utils 包的 scrip_utils 模块中导入 run_script 函数，推测该函数用于运行脚本
from utils.scrip_utils import run_script
# 导入 platform 模块，该模块用于获取平台相关的信息，如计算机名称等
import platform

"""
定义训练集的划分情况，注释部分为旧的划分，下面是新的划分。
键为训练集标识，值为包含训练地块名称的列表。
"""
#TRAIN = {'t1':['esac1','esac2'],
#         't2':['esac1','valdoeiro'],
#         't3':['valdoeiro','esac2']
#        }

TRAIN = {'t1':['data1']
        }

"""
定义测试集的划分情况，键为测试集标识，和训练集标识对应，
值为包含测试地块名称的列表。
"""
TEST = {'t1':['data2']
        }
"""
定义多光谱文件列表，注释部分为其他可选文件，当前使用 'rgb' 和 'nir' 文件。
"""
ms_files = [
            #'all',
            'rgb'
            #'re',
            #'nir'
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

# 定义高光谱文件，当前使用 'rgb' 文件
hd_files = 'rgb'

"""
定义不同网络模型对应的学习率，键为网络模型名称，
值为对应的学习率。
"""
LR = {'segnet':0.0001,'unet_bn':0.0001,'modsegnet':0.00011029}

"""
定义不同网络模型对应的权重衰减系数，键为网络模型名称，
值为对应的权重衰减系数。
"""
WD = {'segnet':0.0061268,'unet_bn':0.00004,'modsegnet':0.0006758}

# 定义训练重复次数，当前设置为 1 次
REPETITIONS = 1

# 定义执行文件名称，即要运行的训练脚本文件
EXEC_FILE = 'train.py'
# 定义执行命令，使用 python3 来运行脚本
CMD = 'python' if sys.platform.startswith('win') else 'python3'
# 定义绘图标志，当前设置为 0，推测用于控制是否绘图
PLOT_FLAG = 0

"""
定义测试参数，包含学习率、权重衰减、批次大小等一系列超参数，
用于在测试环境下训练模型。
"""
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

"""
定义部署参数，包含学习率、权重衰减、批次大小等一系列超参数，
用于在正式环境下训练模型。
"""
DEPLOY_PARAMETERS = {
'LEARNING_RATE': 0.0001,
'WEIGHT_DECAY':  0.00001,
'BATCH_SIZE':  1,
'SHUFFLE':  True,
'MAX_EPOCH': 20,
'VAL_EPOCH': 1,
'amsgrad': True,
'TEMP_SESSION': 'temp',
'AUGMENT': True,
'FRACTION': 1,
'USE_PRETRAINED': False,
'SAVE_PRETRAINED': True
}

"""
更新会话配置文件的函数，根据传入的参数修改会话配置并保存为临时文件。
:param sessionfilepath: 原始会话文件路径（不包含扩展名）
:param **arg: 可变关键字参数，包含各种需要更新的配置参数
:return: 返回临时会话名称和组合后的名称
"""
def UpdateSession(sessionfilepath,**arg):
    # 打印传入的关键字参数，方便调试
    print(arg)
    # 拼接临时会话文件路径，将临时会话名称和 .yaml 扩展名拼接
    #temp_path = os.path.join('/home/lsl24016/myproject/DL_vineyard_segmentation_study-main/session',arg['TEMP_SESSION'] + '.yaml')
    temp_path = os.path.join('C:\\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\session',arg['TEMP_SESSION'] + '.yaml')
    # 获取交叉验证标识
    t = arg['cross_val']
    
    # 获取网络模型名称
    network = arg['network']
    # 根据交叉验证标识从 TRAIN 字典中获取对应的训练地块列表
    train = TRAIN[t]
    # 根据交叉验证标识从 TEST 字典中获取对应的测试地块列表
    test = TEST[t]

    # Remove temp file 
    if os.path.isfile(temp_path):
        os.remove(temp_path)
    # Load parameters from original session file 
    
    session_settings = utils.load_config(os.path.join('C:\\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\session', sessionfilepath + '.yaml'))
    # ===============================================================================
    # Update parameters 
    session_settings['network']['model'] = network
    # 设置 NDVI 索引为 False
    session_settings['network']['index']['NDVI'] = False
    # 设置是否使用预训练模型
    session_settings['network']['pretrained']['use'] = arg['USE_PRETRAINED']
    # 设置是否保存预训练模型
    session_settings['network']['pretrained']['save'] = arg['SAVE_PRETRAINED']
    # 设置预训练模型的保存路径
    session_settings['network']['pretrained']['path'] = os.path.join(sessionfilepath,t)
    # 设置最大训练轮数
    session_settings['max_epochs']= arg['MAX_EPOCH']
    # 设置验证轮次
    session_settings['report_val']= arg['VAL_EPOCH'] 
    # 设置优化器的学习率
    session_settings['optimizer']['lr']= arg['LEARNING_RATE']
    # 设置优化器的权重衰减系数
    session_settings['optimizer']['w_decay']= arg['WEIGHT_DECAY']
    # 设置优化器是否使用 amsgrad
    session_settings['optimizer']['amsgrad']= arg['amsgrad']  
    # 设置数据加载器是否打乱数据
    session_settings['dataset']['loader']['shuffle'] = arg['SHUFFLE']
    # 设置数据加载器的批次大小
    session_settings['dataset']['loader']['batch_size'] = arg['BATCH_SIZE']  
    # 设置是否进行数据增强
    session_settings['dataset']['augment']= arg['AUGMENT'] 
    # 设置训练地块列表
    session_settings['dataset']['train']= train
    # 设置测试地块列表
    session_settings['dataset']['test']= test
    # 设置数据集名称
    session_settings['dataset']['name'] = arg['SENSOR']
    # 设置数据使用比例
    session_settings['dataset']['fraction']= arg['FRACTION']
    # 设置保存文件的名称
    session_settings['saver']['file'] = session_settings['network']['model'] + '_' + t
    # 设置结果保存目录
    session_settings['saver']['result_dir']= os.path.join('results',arg['RUN'])
    # 设置运行标识
    session_settings['run'] = arg['RUN']

    # 处理会话文件路径，将路径分隔符替换为下划线
    sesson_name = '_'.join(sessionfilepath.split(os.sep))
    # 组合生成一个新的名称，包含会话名称、交叉验证标识、网络模型名称等信息
    name = '_'.join([sesson_name,t,network,
                                    'f_' +str(arg['FRACTION']),
                                    'a_' +str(int(arg['AUGMENT'])),
                                    'lr_'+str(arg['LEARNING_RATE']),
                                    'wd_'+str(arg['WEIGHT_DECAY'])
                                    ])
    # ===============================================================================
    # 将更新后的配置信息保存到临时文件中
    utils.save_config(temp_path,session_settings)
    # 返回临时会话名称和组合后的名称
    return(arg['TEMP_SESSION'] ,name)

if __name__ == '__main__':
    
    # 定义运行标识，用于区分不同的运行任务
    RUN = 'lr_study'
    
    # 获取当前计算机的名称
    pc_name = platform.node()
    # 打印当前计算机名称，方便调试和记录运行环境
    print("[INFO][SCRIPT] "+ pc_name)

    # 定义学习率范围，用于学习率研究
    LR_RANGE= [0.000001,0.00001,0.0001,0.001,0.01]
    #LR_RANGE = [3e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4]

    # 根据计算机名称判断运行环境，如果是 'tiago-lp' 则使用测试参数
    if pc_name == 'tiago-lp': # Laptop (Testing)
        parameters = TEST_PARAMETERS
        print("[INFO][SCRIPT] LOADING Test Paramters")
    else: #pc_name == 'DESKTOP-5V7R599': # Desktop (deploy)
        parameters = DEPLOY_PARAMETERS 
        print("[INFO][SCRIPT] LOADING Deploy Paramters")

    # 定义要使用的网络模型列表
    #networks = ['segnet','unet_bn','modsegnet']
    networks = ['segnet']
    # 定义交叉验证标识列表
    tx = ['t1']

    # 固定交叉验证标识为 't1'
    t = 't1' 
    # 根据 REPETITIONS 进行重复训练，当前 REPETITIONS 为 1
    for i in range(1):
        # 遍历不同的网络模型
        for network in networks:    
            # 遍历不同的学习率
            for lr in LR_RANGE:
                #print("[INFO][SCRIPT] Cycle: %f"%(lr))
                # 设置当前学习率
                parameters['LEARNING_RATE'] = lr
                #parameters['WEIGHT_DECAY'] = wd
                # 设置会话根目录为 'ms'
                session_root = 'ms'
                # 设置传感器名称为 'altum'
                parameters['SENSOR'] = 'altum' 
                # 设置运行路径
                parameters['RUN'] = os.path.join(session_root,RUN)
                # 遍历多光谱文件列表
                for file in ms_files:
                    # 打印当前处理的文件名称
                    print("[INFO][SCRIPT] File: " + file)
                    # 拼接原始会话文件路径
                    org_session = os.path.join(session_root,file)
                    # 调用 UpdateSession 函数更新会话配置，返回临时会话名称和组合后的名称
                    session,name = UpdateSession(org_session, cross_val = t, network = network, **parameters)
                    # 在组合名称后面添加重复次数信息
                    name = name + '_i_' + str(i)
                    # 调用 run_script 函数运行训练脚本
                    run_script(session = session, cmd = EXEC_FILE,writer = name)
                

    # 根据 REPETITIONS 进行重复训练，当前 REPETITIONS 为 1
    '''for i in range(1):
        # 遍历不同的网络模型
        for network in networks:    
        #for t in tx:
            # 遍历不同的学习率
            for lr in LR_RANGE:
                # 设置会话根目录为 'hd'
                session_root = 'hd'
                # 设置运行路径
                parameters['RUN'] = os.path.join(session_root,RUN)
                # 设置传感器名称为 'x7'
                parameters['SENSOR'] = 'x7' 
                # 拼接原始会话文件路径
                org_session = os.path.join(session_root,hd_files)
                # 调用 UpdateSession 函数更新会话配置，返回临时会话名称和组合后的名称
                session,name = UpdateSession(org_session, cross_val = t, network = network, **parameters) 
                # 在组合名称后面添加重复次数信息
                name = name + '_i:' + str(i) 
                # 调用 run_script 函数运行训练脚本
                run_script(session = session, cmd = EXEC_FILE,writer = name)'''
