"""Agent 工具：知识库检索总结。

rag_summarize 是本 Agent 的核心工具——优先用它回答依赖内部文档的问题，
避免模型凭空编造库外信息。每次调用都会通过 utils.trace.record_tool 记录
检索片段（RetrievedChunk）、耗时、prompt 与结果长度，供 eval 层回放分析。
"""

from time import perf_counter

from rag.rag_service import RagSummarizeService
from utils.trace import RetrievedChunk, record_tool


# 模块级单例：向量库连接与索引加载开销大，进程内复用一份；
# 连续多个问题的评测轮次不必反复初始化。
rag = RagSummarizeService()


def rag_summarize(query: str) -> str:
    """
    从向量存储（知识库）中检索并总结与用户问题相关的知识。
    当用户询问产品功能、OceanBase/数据库特性、已有文档/资料中的内容，
    或任何需要引用知识库才能准确回答的问题时调用本工具；
    纯闲聊或无需查资料的常识问题不要调用。
    """
    started = perf_counter()
    try:
        result = rag.rag_summarize(query)
    except Exception as exc:
        record_tool(
            "rag_summarize",
            args={"query": query},
            duration_ms=(perf_counter() - started) * 1000,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

    retrieved = [RetrievedChunk(**item) for item in rag.last_retrieved]
    record_tool(
        "rag_summarize",
        args={"query": query},
        duration_ms=(perf_counter() - started) * 1000,
        retrieved=retrieved,
        prompt=rag.last_prompt,
        result_chars=len(result),
    )
    return result
