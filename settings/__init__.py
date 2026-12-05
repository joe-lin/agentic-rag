# -*- coding: utf-8 -*-
"""运行时配置：环境变量 / .env 的**唯一**读取入口。
load_dotenv() 在本包首次导入时执行一次：
    - 本地开发：读 backend/.env
    - 部署环境（CloudBase Run）：读进程环境变量，无 .env 也不报错

约定：任何模块都不得再裸调 os.getenv()，新增配置项一律加到这里。
"""
from __future__ import annotations
import os
import logging
from dotenv import load_dotenv

# 统一命名的模块级 logger，供配置相关的告警/诊断使用
logger = logging.getLogger("agentic-rag.settings")
# 把 .env 里的键值加载进 os.environ；进程环境变量已存在时 load_dotenv 默认不覆盖
load_dotenv()


def _get(name: str, default: str = "") -> str:
    """读取字符串型配置项。

    :param name: 环境变量名（与 .env 中的键名一致）。
    :param default: 变量未设置时返回的默认值，缺省为空串。
    :return: 环境变量对应的字符串值。
    """
    return os.getenv(name, default)


def _bool(name: str, default: bool = False) -> bool:
    """读取布尔型配置项，把常见真值字符串解析为 True。

    仅 "1"/"true"/"yes"/"y"/"on"（忽略大小写与首尾空白）视为 True，
    其余值一律视为 False；变量未设置时返回 default。
    :param name: 环境变量名。
    :param default: 变量未设置时返回的默认值，缺省 False。
    :return: 解析后的布尔值。
    """
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def _int(name: str, default: int = 0) -> int:
    """读取整型配置项。

    变量未设置或值为空串（含纯空白）时返回 default，否则按十进制整数解析。
    :param name: 环境变量名。
    :param default: 变量缺失/为空时返回的默认值，缺省 0。
    :return: 解析后的整数值。
    """
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


# ==================== 日志 ====================
# 全局日志级别（统一转大写），供日志工具设定输出阈值使用
LOG_LEVEL = _get("LOG_LEVEL", "INFO").upper()



# ==================== 模型接入配置 ====================
# 主对话 / 生成模型：RAG 总结链路使用的 ChatOpenAI（见 model/factory.py 的
# chat_model），HyDE 专用模型也复用这三项并强制 temperature=0 以保证召回可复现。
chat_model = _get("CHAT_MODEL", "")
chat_api_key = _get("CHAT_API_KEY", "")
chat_base_url = _get("CHAT_BASE_URL", "")


# Agent 主模型：praisonaiagents 的 LLM（见 model/factory.py 的 praison_llm），
# 用于驱动产品专家等 Agent；模型名需带 provider 前缀（如 openai/...）。
praison_chat_model = _get("PRAISON_CHAT_MODEL", "")
praison_api_key = _get("PRAISON_API_KEY", "")
praison_base_url = _get("PRAISON_BASE_URL", "")

# 嵌入模型：OpenAI 兼容接口（SiliconFlow bge-m3），用于把文档块与查询编码为向量；
# rag_service 的 rerank 接口也复用此处的 base_url / api_key，仅换路径为 /rerank。
embedding_model = _get("EMBEDDING_MODEL", "")
embedding_api_key = _get("EMBEDDING_API_KEY", "")
embedding_base_url = _get("EMBEDDING_BASE_URL", "")

# 向量库
# Chroma 集合名：同一 persist_directory 下用集合名区分不同知识库
collection_name = "agentic-rag"
# Chroma 持久化目录（相对工程根目录，由 get_abs_path 解析为绝对路径）
persist_directory = "data/chroma_db"
# 稠密检索 / 重排后最终返回给 prompt 的参考文档条数
k = 6
# 检索后重排：向量召回 candidate_k 条候选，再用交叉编码器 rerank 取前 k 条。
# 基础 bi-encoder 对“问句 vs 密集事实清单”类查询排序偏弱，reranker 可显著纠正。
rerank_model = _get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
candidate_k = _int("CANDIDATE_K", 20)
# HyDE：检索前先用 LLM 生成“假设性答案”作为检索嵌入，弥补 bi-encoder
# 对“抽象问句 vs 密集事实清单”匹配弱的短板。可设 HYDE_ENABLED=false 关闭。
hyde_enabled = _bool("HYDE_ENABLED", True)

# ==================== 知识库文件与分块 ====================
# 本地知识库根目录（相对路径）：增量加载时扫描该目录下的允许类型文件
data_path = "data"
# 已入库文件的 MD5 记录文件：每次加载前比对，避免同一文件被重复写入向量库
md5_hex_store = "rag/md5.txt"
# 允许入库的知识文件扩展名（不含点），当前支持 txt / pdf
allow_knowledge_file_type = ["txt","pdf"]

# 递归字符切分器参数：单块最大 chunk_size 字符，相邻块保留 chunk_overlap 重叠，
# separators 为按优先级从段落到字符依次尝试的分隔符列表。
chunk_size = 200
chunk_overlap = 20
separators = ["\n\n", "\n", "。", ".","?","？","!", "；"," ",""]

#prompts
# RAG 总结提示词文件路径（见 utils/prompt_loader.load_rag_prompts）
rag_summarize_prompt_path = "prompts/rag_summarize.txt"
# 产品专家 Agent 提示词文件路径（见 utils/prompt_loader.load_product_expert_prompt）
product_expert_prompt = "prompts/product_expert.txt"