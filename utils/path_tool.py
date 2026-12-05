"""路径工具：为整个工程提供统一的绝对路径解析。

约定：所有配置里的相对路径都基于"工程根目录"（本文件所在包的上一级目录）。
调用方只需给出相对路径，统一由 get_abs_path() 拼成绝对路径，避免各模块各自
用 __file__ / cwd 拼路径而引入工作目录依赖。
"""
import os
from pathlib import Path

def get_project_root() -> str:
    """获取工程根目录（本文件所在目录的上一级）。

    以当前文件 path_tool.py 的绝对路径为基准：先取其所在目录（utils/），
    再取上一级即为工程根目录。用 __file__ 而非 os.getcwd()，保证从任意
    工作目录运行都得到同一结果。
    :return: 工程根目录的绝对路径字符串。
    """
    # 当前文件的绝对路径
    current_file= os.path.abspath(__file__)
    # print(current_file)
    # 获取工程的根目录，先获取文件所在的文件夹的绝对路径
    current_dir=os.path.dirname(current_file)
    # print(current_dir)
    # 获取工程根目录
    project_root=os.path.dirname(current_dir)
    # print(project_root)

    return project_root

def get_abs_path(relative_path:str)->str:
    """把相对工程根目录的路径拼成绝对路径。

    :param relative_path: 相对工程根目录的路径，如 "prompts/report_prompt.txt"。
    :return: 拼接后的绝对路径字符串（仅做拼接，不校验路径是否存在）。
    """
    project_root=get_project_root()
    return os.path.join(project_root,relative_path)

if __name__ == '__main__':

    print(get_abs_path("prompts/report_prompt.txt"))
    # print(Path(__file__).parent.parent)
    # print(os.path.dirname(__file__))
    
