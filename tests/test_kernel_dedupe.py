# -*- coding: utf-8 -*-
"""内核 dedupe 验证：校验 rag.rag_service.RagSummarizeService._merge_docs 的去重合并契约。

背景
----
``_merge_docs`` 是检索内核（多路召回 -> 候选去重合并 -> 重排）里的去重步骤，
按「对象身份」合并两批候选并保留先到者顺序。它是纯函数（仅用到 id / list / set），
本身不依赖任何第三方库。

但 ``rag.rag_service`` 在 **模块导入时** 会连带加载 langchain / Chroma /
sentence_transformers / sklearn / 模型工厂等重型依赖，且当前环境存在
numpy / scipy / sklearn 版本冲突，直接 ``import rag.rag_service`` 会失败。
为让验证在「纯标准库、无第三方依赖」的条件下可重复运行，本测试先在
``sys.modules`` 中注入这些导入期依赖的最小桩，再用 ``importlib`` 按文件路径
加载 **真实的 rag_service.py**，随后只调用 ``RagSummarizeService._merge_docs``。

因此：本验证针对生产源码里的真实函数，且不改动任何生产逻辑（只新增本测试文件）。
"""
from __future__ import annotations

import importlib.util
import sys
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


class MergeDocsDedupeTest(unittest.TestCase):
    """覆盖 _merge_docs 的「按对象身份去重、保留先到顺序」契约与边界。"""

    def test_targets_real_service_source(self):
        # 证明被测函数来自仓库里真实的 rag/rag_service.py，而非测试内的替身实现。
        self.assertEqual(_merge_docs.__code__.co_filename, str(SERVICE_PATH))
        self.assertIn("按对象身份去重", _merge_docs.__doc__)

    def test_dedup_by_identity_keeps_first_seen_order(self):
        d1, d2, d3 = _Doc("A"), _Doc("B"), _Doc("C")
        self.assertEqual(_merge_docs([d1, d2], [d2, d3]), [d1, d2, d3])

    def test_all_duplicates_collapse(self):
        d1 = _Doc("A")
        self.assertEqual(_merge_docs([d1], [d1]), [d1])

    def test_second_batch_new_docs_appended_in_order(self):
        d1, d2, d3 = _Doc("A"), _Doc("B"), _Doc("C")
        self.assertEqual(_merge_docs([d1], [d2, d3]), [d1, d2, d3])

    def test_empty_first_batch(self):
        d1, d2 = _Doc("A"), _Doc("B")
        self.assertEqual(_merge_docs([], [d1, d2]), [d1, d2])

    def test_empty_second_batch(self):
        d1, d2 = _Doc("A"), _Doc("B")
        self.assertEqual(_merge_docs([d1, d2], []), [d1, d2])

    def test_both_empty(self):
        self.assertEqual(_merge_docs([], []), [])

    def test_inputs_not_mutated(self):
        d1, d2, d3 = _Doc("A"), _Doc("B"), _Doc("C")
        a, b = [d1, d2], [d2, d3]
        _merge_docs(a, b)
        self.assertEqual(a, [d1, d2])
        self.assertEqual(b, [d2, d3])

    def test_dedup_is_by_identity_not_content(self):
        # 两个内容完全相同但对象不同的 Document 不会被判重（契约：按对象身份）。
        same1, same2 = _Doc("X"), _Doc("X")
        self.assertEqual(_merge_docs([same1], [same2]), [same1, same2])

    def test_returns_new_list(self):
        a = [_Doc("A")]
        out = _merge_docs(a, [])
        self.assertIsNot(out, a)


if __name__ == "__main__":
    unittest.main(verbosity=2)
