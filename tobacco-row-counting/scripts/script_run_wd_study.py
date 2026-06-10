# 导入 sys 模块，该模块提供对 Python 解释器使用或维护的一些变量的访问，以及与解释器进行交互的函数
import sys 
# 导入 os 模块，该模块提供了一种方便的使用操作系统相关功能的方式，如文件和目录操作
import os

# 从 utils 包中导入 utils 模块，推测该模块包含一些通用工具函数
from utils import utils 
# 从 utils 包的 scrip_utils 模块中导入 run_script 函数，推测该函数用于运行脚本
from utils.scrip_utils import run_script
# 导入 platform 模块，该模块用于获取运行 Python 解释器的平台信息
import platform



#TRAIN = {'t1':['esac1','esac2'],
#         't2':['esac1','valdoeiro'],
#         't3':['valdoeiro','esac2']
#        }

# 定义训练集的配置，键为不同的训练场景（t1, t2, t3），值为对应的训练数据集名称列表
TRAIN = {'t1':['data1']

        }

# 定义测试集的配置，键与训练集对应，值为对应的测试数据集名称列表
TEST = {'t1':['data2']
        }

# 定义多光谱文件列表，列出了要使用的多光谱文件类型，部分被注释掉可按需启用
ms_files = [
            #'all',
            'rgb',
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

# 定义高光谱文件类型
hd_files = 'rgb'

# 定义不同网络模型对应的学习率
#LR = {'segnet':0.0001,'unet_bn':0.0001,'modsegnet':0.00011029}
LR ={'segnet':0.0003}
# 定义不同网络模型对应的权重衰减值
WD = {'segnet':0.0061268,'unet_bn':0.00004,'modsegnet':0.0006758}

# 定义训练的重复次数
REPETITIONS = 1

# 定义要执行的训练脚本文件名
EXEC_FILE = 'train.py'
# 定义执行脚本的命令
CMD = 'python3'
# 定义绘图标志，推测用于控制是否绘制训练过程中的图表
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
'FRACTION': 1,
'USE_PRETRAINED': False
}

# 定义部署时使用的参数配置
DEPLOY_PARAMETERS = {
'LEARNING_RATE': 0.0001,
'WEIGHT_DECAY':  0,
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

# 定义 UpdateSession 函数，用于更新会话配置文件
def UpdateSession(sessionfilepath,**arg):
    # 打印传入的关键字参数，方便调试
    print(arg)
    # 拼接临时会话文件的路径，该文件为 YAML 格式
    temp_path = os.path.join('session',arg['TEMP_SESSION'] + '.yaml')
    # 从关键字参数中获取交叉验证的场景名称
    t = arg['cross_val']
    
    # 从关键字参数中获取要使用的网络模型名称
    network = arg['network']
    # 根据交叉验证场景名称从 TRAIN 字典中获取对应的训练数据集
    train = TRAIN[t]
    # 根据交叉验证场景名称从 TEST 字典中获取对应的测试数据集
    test = TEST[t]

    # Remove temp file 
    if os.path.isfile(temp_path):
        os.remove(temp_path)
    # Load parameters from original session file 
    
    #session_settings = utils.load_config(os.path.join('session', sessionfilepath + '.yaml'))
    session_settings = utils.load_config(os.path.join('C:\\Users\GIV\Project\winproject\DL_vineyard_segmentation_study-main\DL_vineyard_segmentation_study-main\session',sessionfilepath + '.yaml'))
    # ===============================================================================
    # Update parameters 
    session_settings['network']['model'] = network
    # 设置是否使用 NDVI 索引
    session_settings['network']['index']['NDVI'] = False
    # 设置是否使用预训练模型
    session_settings['network']['pretrained']['use'] = arg['USE_PRETRAINED']
    # 设置是否保存预训练模型
    session_settings['network']['pretrained']['save'] = arg['SAVE_PRETRAINED']
    # 设置预训练模型的保存路径
    session_settings['network']['pretrained']['path'] = os.path.join(sessionfilepath,t)
    # 设置最大训练轮数
    session_settings['max_epochs']= arg['MAX_EPOCH']
    # 设置验证的轮数间隔
    session_settings['report_val']= arg['VAL_EPOCH'] 
    # 设置优化器的学习率
    session_settings['optimizer']['lr']= arg['LEARNING_RATE']
    # 设置优化器的权重衰减值
    session_settings['optimizer']['w_decay']= arg['WEIGHT_DECAY']
    # 设置优化器是否使用 amsgrad
    session_settings['optimizer']['amsgrad']= arg['amsgrad']  
    # 设置数据集加载时是否打乱数据
    session_settings['dataset']['loader']['shuffle'] = arg['SHUFFLE']
    # 设置数据集加载的批次大小
    session_settings['dataset']['loader']['batch_size'] = arg['BATCH_SIZE']  
    # 设置是否对数据集进行数据增强
    session_settings['dataset']['augment']= arg['AUGMENT'] 
    # 设置训练数据集
    session_settings['dataset']['train']= train
    # 设置测试数据集
    session_settings['dataset']['test']= test
    # 设置数据集的名称
    session_settings['dataset']['name'] = arg['SENSOR']
    # 设置数据集的采样比例
    session_settings['dataset']['fraction']= arg['FRACTION']
    # 设置保存文件的名称
    session_settings['saver']['file'] = session_settings['network']['model'] + '_' + t
    # 设置结果保存的目录路径
    session_settings['saver']['result_dir']= os.path.join('results',NAME)
    # 设置运行的名称
    session_settings['run'] = NAME


    sesson_name = '_'.join(sessionfilepath.split(os.sep))
    # 拼接新的会话名称，包含会话文件名、交叉验证场景、网络模型、采样比例、是否增强、学习率、权重衰减等信息
    name = '_'.join([sesson_name,t,network,
                                    'f_' +str(arg['FRACTION']),
                                    'a_' +str(int(arg['AUGMENT'])),
                                    'lr_'+str(arg['LEARNING_RATE']),
                                    'wd_'+str(arg['WEIGHT_DECAY'])
                                    ])
    # ===============================================================================
    # Save the new settings to temp file
    #utils.save_config(temp_path,session_settings)
    # 先定义项目根目录（scripts 的父目录）
    root_dir = os.path.dirname(os.path.abspath(__file__))  # 获取 scripts 目录路径
    root_dir = os.path.dirname(root_dir)  # 跳转到项目根目录
    # 拼接正确的 temp_path
    temp_path = os.path.join(root_dir, 'session', 'temp.yaml')
    utils.save_config(temp_path, session_settings)
    # 运行脚本，返回临时会话名称和新的会话名称
    return(arg['TEMP_SESSION'] ,name)

if __name__ == '__main__':
    

    NAME = 'ms/wd_study'
    
    # 获取当前计算机的名称
    pc_name = platform.node()
    # 打印当前计算机的名称，方便调试和记录
    print("[INFO][SCRIPT] "+ pc_name)

    # 定义权重衰减的取值范围
    WD_RANGE= [0.000001,0.00001,0.0001,0.001,0.01]

    # 根据计算机名称判断运行环境，如果是 'tiago-lp' 则认为是笔记本测试环境
    if pc_name == 'tiago-lp': # Laptop (Testing)
        # 加载测试参数配置
        parameters = TEST_PARAMETERS
        print("[INFO][SCRIPT] LOADING Test Paramters")
    else: #pc_name == 'DESKTOP-5V7R599': # Desktop (deploy)
        parameters = DEPLOY_PARAMETERS 
        print("[INFO][SCRIPT] LOADING Deploy Paramters")

    # 定义要使用的网络模型列表
    #networks = ['segnet','unet_bn','modsegnet']
    # 以下是注释掉的代码，仅使用 'segnet' 模型进行测试
    networks = ['segnet']
    # 定义交叉验证的场景列表
    tx = ['t1']


    
    t = 't1' 
    # 按照重复次数进行循环
    for i in range(1):
        # 遍历要使用的网络模型
        for network in networks:    
        # 以下是注释掉的代码，原本用于遍历所有交叉验证场景
        #for t in tx:
            # 遍历权重衰减的取值范围
            for wd in WD_RANGE:
                # 以下是注释掉的代码，原本用于打印学习率信息
                #print("[INFO][SCRIPT] Cycle: %f"%(lr))
                # 根据当前网络模型设置学习率
                parameters['LEARNING_RATE'] = LR[network]
                # 根据当前权重衰减值更新参数配置
                parameters['WEIGHT_DECAY'] = wd
                
                # 定义多光谱会话的根目录
                ms_session_root = 'ms'
                # 设置传感器名称
                parameters['SENSOR'] = 'altum' 
                # 遍历多光谱文件列表
                for file in ms_files:
                    # 打印当前处理的文件名称
                    print("[INFO][SCRIPT] File: " + file)
                    # 拼接原始会话文件的路径
                    org_session = os.path.join(ms_session_root,file)
                    # 调用 UpdateSession 函数更新会话配置文件，并获取临时会话名称和新的会话名称
                    session,name = UpdateSession(org_session, cross_val = t, network = network, **parameters)
                    # 在新的会话名称后添加重复次数信息
                    name = name + '_i_' + str(i)
                    # 调用 run_script 函数运行训练脚本
                    run_script(session = session, cmd = EXEC_FILE,writer = name)
                
                # 以下是注释掉的代码，原本用于打印测试场景信息
                #print("[SCRIPT] Test: " + t)
                
                # 以下是注释掉的代码，原本用于处理高光谱数据
                #hd_session_root =  'hd'
                #parameters['SENSOR'] = 'x7' 
                #org_session = os.path.join(hd_session_root,hd_files)
                #session,name = UpdateSession(org_session, cross_val = t, network = network, **parameters) 
                #name = name + '_i:' + str(i) 
                #run_script(session = session, cmd = EXEC_FILE,writer = name)
