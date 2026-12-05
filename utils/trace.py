# -*- coding: utf-8 -*-
"""评测链路追踪：极轻量、零外部依赖，业务代码可安全 import。

设计约束（写在这里而不是写文档）：
- 用模块级单例 sink 而非 contextvar：PraisonAI 内部可能切线程，contextvar
  不会自动向线程池传播，工具调用记录会丢；模块级引用在同一进程内一定拿得到。
- 代价是不能并发。评测 runner 严格串行；生产侧若并发执行，不要开启追踪。
- 业务代码只在 sink 存在时记一笔，sink 为空时开销只有一次 if 判断。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Any


@dataclass
class RetrievedChunk:
    """一次工具调用命中的单个检索片段（用于评测回放分析）。

    字段：
        chunk_id: 片段唯一标识。
        source: 来源文档/文件路径。
        page: 页码或位置（类型不限）。
        preview: 片段内容预览文本。
    """
    chunk_id: str = ""
    source: str = ""
    page: Any = ""
    preview: str = ""


@dataclass
class ToolCall:
    """一次 Agent 工具调用的完整记录。

    字段：
        name: 工具名。
        args: 调用参数字典。
        duration_ms: 调用耗时（毫秒）。
        retrieved: 本次调用检索到的 RetrievedChunk 列表。
        prompt: 送入模型的最终 prompt（调试用）。
        result_chars: 返回结果的字符数。
        error: 调用失败时的错误信息，成功为空串。
    """
    name: str
    args: dict = field(default_factory=dict)
    duration_ms: float = 0.0
    retrieved: list = field(default_factory=list)
    prompt: str = ""
    result_chars: int = 0
    error: str = ""


@dataclass
class RunTrace:
    """一次问答（一问一 trace）的完整调用链。

    字段：
        question / answer: 用户问题与最终答案。
        tool_calls: 按时间顺序记录的 ToolCall 列表。
        error: 运行级错误信息。
        duration_ms: 整轮耗时（由 end() 回填）。
        _t0: 起始单调时钟，内部计时用，不参与序列化（repr=False）。
    """
    question: str = ""
    answer: str = ""
    tool_calls: list = field(default_factory=list)
    error: str = ""
    duration_ms: float = 0.0
    _t0: float = field(default_factory=perf_counter, repr=False)

    def to_dict(self) -> dict:
        """序列化为可 JSON 化的字典，剔除内部计时字段 _t0。

        :return: 不含 _t0 的字段字典。
        """
        data = asdict(self)
        data.pop("_t0", None)
        return data


@dataclass
class RunResult:
    """run() 的统一返回类型。评测侧只依赖本模块，不依赖带连字符的入口文件名。"""
    answer: str
    trace: RunTrace

    def to_dict(self) -> dict:
        """把答案与 trace 一起序列化为字典。

        :return: 形如 {"answer": str, "trace": dict} 的字典。
        """
        return {"answer": self.answer, "trace": self.trace.to_dict()}


# 当前活跃的 trace 单例（模块级，跨线程可见）；None 表示未开启追踪
_ACTIVE: RunTrace | None = None


def begin(question: str) -> RunTrace:
    """开启一轮追踪，创建并登记新的 RunTrace。

    :param question: 本轮用户问题。
    :return: 新建的 RunTrace（同时置为当前活跃 trace）。
    """
    global _ACTIVE
    _ACTIVE = RunTrace(question=question, _t0=perf_counter())
    return _ACTIVE


def current() -> RunTrace | None:
    """返回当前活跃的 RunTrace；未开启追踪时为 None。

    :return: 当前 RunTrace 或 None。
    """
    return _ACTIVE


def end(trace: RunTrace) -> RunTrace:
    """结束一轮追踪：回填整轮耗时并清空活跃 trace。

    仅当传入的 trace 仍是当前活跃 trace 同一对象时才清空 _ACTIVE，
    避免误清理由其他轮次新开启的 trace。
    :param trace: begin() 返回的 RunTrace。
    :return: 回填了 duration_ms 的同一个 RunTrace。
    """
    global _ACTIVE
    trace.duration_ms = (perf_counter() - trace._t0) * 1000
    if _ACTIVE is trace:
        _ACTIVE = None
    return trace


def record_tool(
    name: str,
    args: dict | None = None,
    duration_ms: float = 0.0,
    retrieved: list | None = None,
    prompt: str = "",
    result_chars: int = 0,
    error: str = "",
) -> None:
    """记录一次工具调用到当前活跃 trace。

    未开启追踪（current() 为 None）时直接返回，开销仅一次判空；这是业务代码
    可以无条件调用本函数而不会拖慢生产路径的前提。
    :param name: 工具名。
    :param args: 调用参数，None 时记为空字典 {}。
    :param duration_ms: 调用耗时，记录时四舍五入保留两位小数。
    :param retrieved: 检索片段列表，None 时记为空列表 []。
    :param prompt: 送入模型的最终 prompt。
    :param result_chars: 返回结果字符数。
    :param error: 错误信息，成功为空串。
    """
    trace = current()
    if trace is None:
        return
    # 构造 ToolCall 并追加到调用链；None 入参统一归一化为空容器
    trace.tool_calls.append(
        ToolCall(
            name=name,
            args=args or {},
            duration_ms=round(duration_ms, 2),
            retrieved=retrieved or [],
            prompt=prompt,
            result_chars=result_chars,
            error=error,
        )
    )
