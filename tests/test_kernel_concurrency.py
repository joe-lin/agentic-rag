# -*- coding: utf-8 -*-
"""并发验证：校验 rag.rag_service.RagSummarizeService._merge_docs 在多线程并发调用下的行为契约。

背景
----
``_merge_docs`` 是检索内核（多路召回 -> 候选去重合并 -> 重排）里的去重步骤，
按「对象身份」合并两批候选并保留先到者顺序，是纯函数（仅用到 id / list / set）。

``rag.rag_service`` 在模块导入期会连带加载 langchain / Chroma / sentence_transformers /
sklearn 等重型依赖，且当前环境存在 numpy / scipy / sklearn 版本冲突，直接 import 会失败。
与「内核 dedupe 验证」一致：先在 ``sys.modules`` 注入这些导入期依赖的最小桩，再用
``importlib`` 按文件路径加载 **真实的 rag_service.py**，随后只调用 ``_merge_docs``，
使验证在「纯标准库、无第三方依赖」的条件下可重复运行。

并发验证覆盖：
  1) 用 Barrier 强制多线程同时进入，各线程使用各自的文档，结果互不串扰；
  2) 共享的输入列表在大量并发调用下不被修改（无副作用）；
  3) 同一组输入在大量并发重复调用下结果确定、可复现；
  4) 被测函数确实来自仓库里真实的生产源码（而非测试内替身）。

因此：本验证针对生产源码里的真实函数，且不改动任何生产逻辑（只新增本测试文件）。
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import sys
import threading
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVICE_PATH = REPO_ROOT / "rag" / "rag_service.py"


def _module(name: str, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def _package(name: str):
    m = types.ModuleType(name)
    m.__path__ = []  # 标记为包，且不挂载真实子模块
    return m


def _attach(parent_name: str, child_name: str, child):
    """把子模块同时挂到父包属性与 sys.modules，避免 from X.Y import Z 解析异常。"""
    sys.modules[child_name] = child
    parent = sys.modules.get(parent_name)
    if parent is not None:
        setattr(parent, child_name.rsplit(".", 1)[-1], child)


class _Doc:
    """langchain_core.documents.Document 的最小替身：仅要求可被 id() 区分。"""

    def __init__(self, page_content: str = ""):
        self.page_content = page_content

    def __repr__(self):
        return f"_Doc({self.page_content!r})"


class _Noop:
    """占位替身：StrOutputParser / PromptTemplate / VectorStoreService / 模型对象等。"""

    def __init__(self, *args, **kwargs):
        pass

    def __or__(self, other):
        return self

    def __ror__(self, other):
        return self

    @staticmethod
    def from_template(*args, **kwargs):
        return _Noop()

    def invoke(self, *args, **kwargs):
        return ""


class _NoopLogger:
    def debug(self, *a, **k):
        pass

    info = warning = error = exception = debug


def _load_real_service():
    """注入最小桩后按路径加载真实模块，返回其 RagSummarizeService 类。"""
    sys.modules["langchain_core"] = _package("langchain_core")
    _attach("langchain_core", "langchain_core.documents",
            _module("langchain_core.documents", Document=_Doc))
    _attach("langchain_core", "langchain_core.output_parsers",
            _module("langchain_core.output_parsers", StrOutputParser=_Noop))
    _attach("langchain_core", "langchain_core.prompts",
            _module("langchain_core.prompts", PromptTemplate=_Noop))
    _attach("langchain_core", "langchain_core.messages",
            _module("langchain_core.messages", HumanMessage=_Noop))
    sys.modules["requests"] = _module("requests")

    sys.modules["rag"] = _package("rag")
    _attach("rag", "rag.vector_store",
            _module("rag.vector_store", VectorStoreService=_Noop))
    sys.modules["utils"] = _package("utils")
    _attach("utils", "utils.prompt_loader",
            _module("utils.prompt_loader", load_rag_prompts=lambda: ""))
    _attach("utils", "utils.logger_handler",
            _module("utils.logger_handler", logger=_NoopLogger()))
    sys.modules["model"] = _package("model")
    _attach("model", "model.factory",
            _module("model.factory", chat_model=_Noop(), hyde_chat_model=_Noop()))
    sys.modules["settings"] = _module(
        "settings",
        embedding_api_key="", embedding_base_url="", rerank_model="",
        candidate_k=10, k=3, hyde_enabled=False,
    )

    spec = importlib.util.spec_from_file_location("rag_service_under_test", SERVICE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RagSummarizeService


RagSummarizeService = _load_real_service()
_merge_docs = RagSummarizeService._merge_docs


class MergeDocsConcurrencyTest(unittest.TestCase):
    """并发验证 _merge_docs：独立性、无副作用、确定性。"""

    WORKERS = 16

    def test_targets_real_service_source(self):
        # 证明被测函数来自仓库里真实的 rag/rag_service.py，而非测试内的替身实现。
        self.assertEqual(_merge_docs.__code__.co_filename, str(SERVICE_PATH))
        self.assertIn("按对象身份去重", _merge_docs.__doc__)

    def test_concurrent_calls_are_independent(self):
        """Barrier 强制 16 个线程同时进入；各线程用各自的文档，结果互不串扰。"""
        n = self.WORKERS
        barrier = threading.Barrier(n)

        def worker(i: int):
            a = [_Doc(f"A{i}-{j}") for j in range(4)]
            overlap = a[1]  # 与 a 中已有文档重复，合并时应被去重
            b = [overlap, *[_Doc(f"B{i}-{j}") for j in range(3)]]
            barrier.wait()  # 同时起跑，最大化并发重叠
            return i, a, b, _merge_docs(a, b)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(worker, range(n)))

        self.assertEqual(len(results), n)
        for i, a, b, merged in results:
            # 期望：先 a 全部（4 个），再 b 中未重复的 3 个；overlap 被丢弃。
            expected = a + b[1:]
            self.assertEqual(merged, expected)  # _Doc 默认按对象身份相等
            self.assertEqual(len(merged), 7)
            self.assertIs(merged[0], a[0])      # 保留先到者顺序
            self.assertIs(merged[4], b[1])
            # 结果列表里不能混入其它线程的文档
            self.assertTrue(all(getattr(d, "page_content", "").startswith((f"A{i}-", f"B{i}-"))
                                for d in merged))

    def test_shared_inputs_not_mutated_under_concurrency(self):
        """多个线程并发、反复读取同一组输入，输入列表不得被修改。"""
        a = [_Doc(f"A{j}") for j in range(5)]
        b = [_Doc(f"B{j}") for j in range(5)]
        a_before, b_before = list(a), list(b)
        n = self.WORKERS
        barrier = threading.Barrier(n)

        def worker(_):
            barrier.wait()
            for _ in range(50):
                out = _merge_docs(a, b)
                if out is a:  # 必须返回新列表，而非复用输入
                    return False
            return True

        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            outcomes = list(ex.map(worker, range(n)))

        self.assertTrue(all(outcomes))
        self.assertEqual(a, a_before)
        self.assertEqual(b, b_before)

    def test_deterministic_result_under_concurrency(self):
        """同一组输入在大量并发重复调用下，结果确定、可复现。"""
        a = [_Doc(f"A{j}") for j in range(6)]
        b = [a[0], a[2], _Doc("X"), _Doc("Y")]  # a[0]/a[2] 重复，应被去重
        expected = a + b[2:]
        n = self.WORKERS
        barrier = threading.Barrier(n)

        def worker(_):
            barrier.wait()
            return [_merge_docs(a, b) for _ in range(50)]

        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            batches = list(ex.map(worker, range(n)))

        for batch in batches:
            for merged in batch:
                self.assertEqual(merged, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
