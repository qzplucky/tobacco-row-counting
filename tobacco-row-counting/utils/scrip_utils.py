
"""
此模块定义了用于运行脚本的函数，以及获取当前代码行号、函数名和文件名的辅助函数。
"""

# 导入操作系统相关功能的模块，用于执行系统命令和文件路径操作
import os

def run_script(**arg):
    """
    根据传入的参数构建并执行终端命令，通常用于运行 Python 脚本。

    :param arg: 可变关键字参数，可包含以下键：
        - model: 模型名称，用于添加 '--model' 参数。
        - session: 会话名称，会添加 '--session' 参数。
        - cmd: 要执行的 Python 脚本名称。
        - results: 结果路径，用于添加 '--results' 参数。
        - plot: 是否绘图的标志，用于添加 '--plot' 参数。
        - writer: 写入器相关信息，用于添加 '--writer' 参数。
        - pretrained: 预训练模型路径，若对应 .pth 文件存在，则添加 '--pretrained' 参数。
    """
    # 初始化存储训练参数的列表
    train_arg_list = []

    # 检查参数中是否包含 'model' 键
    if "model" in arg:
        # 从参数中获取模型名称
        model = arg['model']
        # 向训练参数列表中添加 '--model' 参数
        train_arg_list.append('--model')
        # 向训练参数列表中添加模型名称
        train_arg_list.append(model)

    # 从参数中获取会话名称
    session = arg['session']
    # 从参数中获取要执行的命令（通常是 Python 脚本名）
    cmd = arg['cmd']

    # 向训练参数列表中添加 '--session' 参数
    train_arg_list.append('--session')
    # 向训练参数列表中添加会话名称
    train_arg_list.append(session)

    # 检查参数中是否包含 'results' 键
    if 'results' in arg:
        # 从参数中获取结果路径
        value = arg['results']
        # 向训练参数列表中添加 '--results' 参数
        train_arg_list.append('--results')
        # 向训练参数列表中添加结果路径
        train_arg_list.append(value)

    # 检查参数中是否包含 'plot' 键
    if 'plot' in arg:
        # 从参数中获取绘图标志并转换为字符串
        value = str(arg['plot'])
        # 向训练参数列表中添加 '--plot' 参数
        train_arg_list.append('--plot')
        # 向训练参数列表中添加绘图标志
        train_arg_list.append(value)

    # 检查参数中是否包含 'writer' 键
    if 'writer' in arg:
        # 从参数中获取写入器信息
        value = arg['writer']
        # 向训练参数列表中添加 '--writer' 参数
        train_arg_list.append('--writer')
        # 向训练参数列表中添加写入器信息
        train_arg_list.append(value)

    # 检查参数中是否包含 'pretrained' 键
    if "pretrained" in arg:
        # 从参数中获取预训练模型路径
        value = arg['pretrained']
        # 检查指定路径下的 .pth 文件是否存在
        if os.path.isfile(value + '.pth'):
            # 若文件存在，向训练参数列表中添加 '--pretrained' 参数
            train_arg_list.append('--pretrained')
            # 向训练参数列表中添加预训练模型路径
            train_arg_list.append(value)

    # 将训练参数列表中的元素用空格连接成一个字符串
    train_arg = ' '.join(train_arg_list)
    # 构建完整的终端命令列表，包含 Python 解释器、忽略警告选项、要执行的命令和训练参数
    # 确保使用正确的train.py路径
    #cmd_path = '/home/lsl24016/myproject/DL_vineyard_segmentation_study-main/train_fourloss_cldice_logs.py'
    cmd_path = 'C:\\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\\train.py'
    terminal_cmd_list = ['python','-W','ignore' , cmd_path, train_arg]
    #terminal_cmd_list = ['python', '-W', 'ignore', cmd, train_arg]
    # 将终端命令列表中的元素用空格连接成一个完整的命令字符串
    terminal_cmd = ' '.join(terminal_cmd_list)

    # 打印分隔线，用于在输出中区分不同的命令执行信息
    print("\n\n======================================================")
    print("======================================================\n\n")

    # 打印即将执行的命令信息
    print("[INF] $: %s\n" % (terminal_cmd))
    # 执行构建好的终端命令
    os.system(terminal_cmd)

# 导入 inspect 模块，用于获取运行时的堆栈信息
import inspect

def __LINE__():
    """
    获取调用此函数的代码所在的行号。

    :return: 调用此函数的代码所在的行号。
    """
    # 获取当前的调用堆栈信息
    stack_t = inspect.stack()
    # 获取调用此函数的帧的信息
    ttt = inspect.getframeinfo(stack_t[1][0])
    # 返回调用此函数的代码所在的行号
    return ttt.lineno

def __FUNC__():
    """
    获取调用此函数的代码所在的函数名。

    :return: 调用此函数的代码所在的函数名。
    """
    # 获取当前的调用堆栈信息
    stack_t = inspect.stack()
    # 获取调用此函数的帧的信息
    ttt = inspect.getframeinfo(stack_t[1][0])
    # 返回调用此函数的代码所在的函数名
    return ttt.function

def __FILE__():
    """
    获取调用此函数的代码所在的文件名。

    :return: 调用此函数的代码所在的文件名。
    """
    # 获取当前的调用堆栈信息
    stack_t = inspect.stack()
    # 获取调用此函数的帧的信息
    ttt = inspect.getframeinfo(stack_t[1][0])
    # 返回调用此函数的代码所在的文件名
    return ttt.filename