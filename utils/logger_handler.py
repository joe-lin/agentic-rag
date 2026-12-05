"""日志工具：统一配置并对外暴露全局 logger。

约定：
- 同时输出到控制台（默认 INFO 及以上）与按天分文件（默认 DEBUG 及以上）；
- 模块导入即构造单例 logger，业务代码统一 `from utils.logger_handler import logger`。
"""
import sys
from pathlib import Path
# 把项目根目录加入模块搜索路径，保证从任意工作目录运行时都能 import 本地包
sys.path.append(str(Path(__file__).parent.parent))

import logging
from utils.path_tool import get_abs_path

import os
from datetime import time, datetime

# 日志保存的根目录
LOG_ROOT=get_abs_path("logs")

# 确保日志的目录所在
os.makedirs(LOG_ROOT,exist_ok=True)

# 日志的格式配置 error info debug
DEFAULT_LOG_FORMAT= logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
)

def get_logger(
        name: str= "agent-rag",
        console_level:int =logging.INFO,        # 只输出info级别以上的日志信息，避免debug垃圾信息
        file_level: int=logging.DEBUG,
        log_file =None,
) -> logging.Logger:
    """构建（或复用）一个带控制台 + 文件双 Handler 的日志器。

    通过 logger.handlers 判重保证幂等：同名 logger 重复调用不会叠加 Handler，
    避免日志被重复打印。日志文件默认按 `logs/{name}_{日期}.log` 命名。
    :param name: 日志器名称，同时用作默认日志文件名前缀。
    :param console_level: 控制台输出的最低级别，默认 INFO。
    :param file_level: 文件输出的最低级别，默认 DEBUG。
    :param log_file: 自定义日志文件路径；为 None 时按日期自动生成。
    :return: 配置好的 logging.Logger 实例。
    """
    logger =logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # 避免重复添加Handler,如果存在,不重复打印日志
    if logger.handlers:
        return logger
    # 控制台Handler
    console_handler= logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)

    logger.addHandler(console_handler)

    # 文件Handler
    if not log_file:            # 日志文件的存放路径
        log_file= os.path.join(LOG_ROOT,f"{name}_{datetime.now().strftime('%Y%m%d')}.log")

    file_handler=logging.FileHandler(log_file,encoding='utf-8')
    file_handler.setLevel(file_level)
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)

    logger.addHandler(file_handler)

    return logger

# 快捷获取日志器
logger=get_logger()

if __name__== '__main__':
    # 模块自测：分别打印四个级别的日志，验证控制台与文件 Handler 均生效
    logger.info("信息日志")
    logger.error("错误日志")
    logger.warning("警告日志")
    logger.debug("调试日志")
