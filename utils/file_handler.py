"""文件处理工具：MD5 计算、目录文件筛选、知识库文件加载。

主要供 rag/vector_store.py 增量加载知识库时使用：
- get_file_md5_hex：流式计算文件 MD5，作为增量去重的指纹；
- listdir_with_allowed_type：按后缀白名单过滤出允许类型的知识库文件；
- pdf_loader / txt_loader：把 PDF / TXT 读成 LangChain Document 列表。
"""
import sys
from pathlib import Path
# 把项目根目录加入模块搜索路径，保证从任意工作目录运行时都能 import 本地包
sys.path.append(str(Path(__file__).parent.parent))

import os,hashlib
from utils.logger_handler import logger

# ===== 第三方依赖 =====
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader,TextLoader

def get_file_md5_hex(filepath:str):         # 获取文件的md5的十六进制字符串
    """流式计算文件内容的 MD5，返回十六进制字符串。

    以 4KB 分块读取，避免大文件一次性载入内存。路径不存在、不是普通文件或
    读取过程中抛异常时记录 error 日志并返回 None，交由调用方按"无法判重"处理。
    :param filepath: 待计算的文件路径。
    :return: 32 位 MD5 十六进制字符串；失败返回 None。
    """
    if not os.path.exists(filepath):
        logger.error(f"[MD5计算]文件{filepath}不存在")
        return
    if not os.path.isfile(filepath):
        logger.error(f"[MD5计算]路径{filepath}不是文件")
        return

    md5_obj = hashlib.md5()
    chunk_size=4096     # 4KB分片，避免文件过大爆内存
    try:
            with open(filepath, "rb")as f:  # 必须二进制读取
                while chunk:=f.read(chunk_size):
                    md5_obj.update(chunk)

            md5_hex=md5_obj.hexdigest()
            return md5_hex
    except Exception as  e:
        logger.error(f"计算文件{filepath}md5失败，{str(e)}")
        return None

def listdir_with_allowed_type(path:str,allowed_types:tuple[str]):   # 返回文件夹内的文件列表（允许的文件后缀）
    """列出目录下所有后缀命中白名单的文件，返回其路径元组。

    :param path: 待扫描的目录路径。
    :param allowed_types: 允许的文件后缀元组，如 (".txt", ".pdf")。
    :return: 匹配文件的完整路径元组；path 不是目录时记录 error 日志并原样
             返回 allowed_types 入参（沿用历史行为）。
    """
    files= []
    if not os.path.isdir(path):
        logger.error(f"[lisdir_with_allowed_type]{path}不是文件夹")
        return allowed_types

    # 仅保留后缀命中的文件，并拼接为完整路径
    for f in os.listdir(path):
        if f.endswith(allowed_types):
            files.append(os.path.join(path,f))
    return tuple(files)

def pdf_loader(filepath:str,passwd=None)->list[Document]:
    """用 PyPDFLoader 读取 PDF，按页拆成 LangChain Document 列表。

    :param filepath: PDF 文件路径。
    :param passwd: 加密 PDF 的打开密码，无密码时为 None。
    :return: 每页一个 Document 的列表。
    """

    return PyPDFLoader(filepath,passwd).load()

def txt_loader(filepath:str)->list[Document]:
    """用 TextLoader 以 UTF-8 读取纯文本，返回 LangChain Document 列表。

    :param filepath: 文本文件路径。
    :return: 通常含单个 Document 的列表（整篇文本作为一个文档）。
    """

    return TextLoader(filepath,encoding="utf-8").load()
