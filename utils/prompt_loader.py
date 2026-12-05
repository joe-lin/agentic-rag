
"""提示词加载工具：从 settings 指定的路径读取提示词文本。

对外提供两个加载函数，分别供产品专家 Agent 与 RAG 总结链路使用：
- load_product_expert_prompt：读取"产品经理/产品专家"提示词；
- load_rag_prompts：读取 RAG 总结提示词。
两者都先用 get_abs_path 把配置里的相对路径解析为绝对路径，再以 UTF-8 读取，
任何读取/配置异常都会记录 error 日志后原样抛出，交由上层处理。
"""
import sys
from pathlib import Path
# 把项目根目录加入模块搜索路径，保证从任意工作目录运行时都能 import 本地包
sys.path.append(str(Path(__file__).parent.parent))

# from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger
from settings import rag_summarize_prompt_path, product_expert_prompt



#产品经理提示词
def load_product_expert_prompt():
    """读取并返回产品专家提示词文本。

    从 settings.product_expert_prompt 取得相对路径，解析为绝对路径后读取。
    :return: 提示词文件的 UTF-8 文本内容。
    :raises KeyError: settings 中缺少对应配置项。
    :raises Exception: 读取文件失败（记录日志后原样抛出）。
    """
    try:
        product_expert = get_abs_path(product_expert_prompt)
    except KeyError as e:
        logger.error(f"[load_product_expert_prompt]在配置项中没有product_expert_prompt配置项")
        raise e

    try:
        return open(product_expert, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_product_expert_prompt]解析报告生成提示词出错，{str(e)}")
        raise e

# RAG提示词
def load_rag_prompts():
    """读取并返回 RAG 总结提示词文本。

    从 settings.rag_summarize_prompt_path 取得相对路径，解析为绝对路径后读取。
    :return: 提示词文件的 UTF-8 文本内容。
    :raises KeyError: settings 中缺少对应配置项。
    :raises Exception: 读取文件失败（记录日志后原样抛出）。
    """
    try:
        rag_prompt_path = get_abs_path(rag_summarize_prompt_path)
    except KeyError as e:
        logger.error(f"[load_rag_prompts]在settings配置项中没有 rag_summarize_prompt_path 配置项")
        raise e

    try:
        return open(rag_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_rag_prompts]解析RAG提示词出错，{str(e)}")
        raise e




if __name__=='__main__':
    # 模块自测入口：打印产品专家提示词，验证路径解析与读取链路
    print(load_product_expert_prompt())

    