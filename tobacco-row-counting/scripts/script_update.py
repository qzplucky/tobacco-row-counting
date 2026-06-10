# 导入 gitpython 库，用于在 Python 中操作 Git 仓库，注释里给出了相关参考链接
import git # https://stackoverflow.com/questions/27400619/how-to-construct-git-diff-query-in-python
# 导入 sys 模块，该模块提供了一些变量和函数，用于操作 Python 解释器相关的运行时环境
import sys 
# 导入 shutil 模块，该模块提供了高级的文件和目录操作功能，如文件复制、移动等
import shutil
# 导入 argparse 模块，用于解析命令行参数，方便编写用户友好的命令行接口
import argparse
# 导入 os 模块，该模块提供了与操作系统进行交互的功能，如文件和目录操作、环境变量等
import os
# 导入 pathlib 模块，该模块提供了面向对象的文件系统路径操作功能
import pathlib


def parse_git_arg(arg):
    """
    解析 Git diff 命令的输出结果，提取出发生变更的文件名称。

    :param arg: Git diff 命令的输出字符串
    :return: 提取出的变更文件名称列表
    """
    # 按 'M\t' 对输入字符串进行分割，'M' 在 Git 中通常表示文件被修改
    list_files = arg.split('M\t')
    out_list=[]
    for a in list_files:
        # 如果元素为空字符串，则跳过当前循环
        if a == '':
            continue 
        # 按换行符 '\n' 对元素进行分割，取第一个元素作为清理后的文件名
        clean_name = a.split('\n')[0]
        # 将清理后的文件名添加到结果列表中
        out_list.append(clean_name)
    # 返回变更文件名称列表
    return out_list

def update_changed_files(dest_dir):
    """
    将 Git 仓库中发生变更的文件复制到指定的目标目录。

    :param dest_dir: 目标目录路径，变更文件将被复制到该目录
    """
    # 检查目标目录是否存在，如果不存在则创建该目录
    if not os.path.isdir(dest_dir):
        os.makedirs(dest_dir)

    repo = git.Repo('')
    # 调用 git.diff 方法，传入 name-status 参数，获取 Git 仓库中文件的变更状态信息
    git_arg = repo.git.diff(**{'name-status': True})
    # 调用 parse_git_arg 函数，解析变更信息，得到变更文件名称列表
    changed_files = parse_git_arg(git_arg)
    
    # 打印提示信息，表明下面将输出变更的文件
    print("Changed Files\n")
    # 遍历变更文件名称列表，逐行打印每个变更文件的名称
    [print(file) for file in changed_files]
    
    # 遍历变更文件名称列表
    for file in changed_files:
        # 拼接目标文件的完整路径，将变更文件复制到该路径
        destination = os.path.join(dest_dir, file)
        try:
            # 尝试将变更文件复制到目标路径
            shutil.copy(file, destination)
        except Exception as e:
            # 如果复制过程中出现异常，打印错误信息，提示文件未成功复制
            print(f"[Error] File not copied: {destination}")

if __name__ == '__main__':
    # 创建一个 argparse.ArgumentParser 对象，用于解析命令行参数，传入的参数是程序的名称或描述
    parser = argparse.ArgumentParser("./infer.py")

    # 向解析器中添加一个命令行参数 --root，其短形式为 -m
    # type 指定参数的类型为字符串
    # required 表示该参数是否为必需参数，这里设置为 False 表示可选
    # default 设置参数的默认值
    # help 为该参数提供帮助信息，说明该参数的作用
    parser.add_argument(
        '--root', '-m',
        type=str,
        required=False,
        default='/home/tiago/desktop_home/workspace',
        help='Directory to get the trained model.'
    )
    # 调用 parse_known_args 方法解析命令行参数，返回解析后的参数和未解析的参数
    FLAGS, unparsed = parser.parse_known_args()
    # 从解析后的参数中获取 --root 参数的值，赋值给变量 root
    root = FLAGS.root
    
    # 使用 pathlib.Path(__file__).parent.absolute().name 获取当前脚本所在目录的名称
    package_name = pathlib.Path(__file__).parent.absolute().name
    # 拼接目标目录的完整路径，将 root 和当前脚本所在目录名称组合
    dst_dir = os.path.join(root, package_name)
    # 注释掉的代码，原本用于打印当前脚本所在目录的名称
    # print(package_name)

    # 调用 update_changed_files 函数，将 Git 仓库中变更的文件复制到目标目录
    update_changed_files(dst_dir)
 

  

  


 


