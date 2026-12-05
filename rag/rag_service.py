"""
RAG 总结服务模块（rag.rag_service）
=====================================

实现“检索增强生成（RAG）”主链路：接收用户提问 -> 多路召回并精排参考资料
（HyDE 假设答案 + 向量召回 + 词法召回 + 交叉编码器重排）-> 拼接 prompt
-> 调用对话大模型生成总结回复。

评测支持：实例上记录最近一次调用的检索证据（last_retrieved）与最终
prompt（last_prompt），由上层工具取走写入 trace，避免 rag 层反向依赖评测设施。
注意：单例 + 实例属性记录，仅适用于串行调用（评测 runner 已保证）。

本模块可独立运行（__main__）：构造服务并对示例提问做一次总结。
"""

import sys
import os
from pathlib import Path

# 把项目根目录加入模块搜索路径，保证从任意工作目录运行时都能 import 本地包
sys.path.append(str(Path(__file__).parent.parent))


# 历史遗留的独立说明字符串（非模块/类 docstring）：概述总结服务类的职责。
# 各属性、方法的用途与参数/返回值说明，以下方 RagSummarizeService 类的文档为准。
"""
总结服务类：用户提问，搜索参考资料，将提问和参考资料提交给模型，让模型总结回复
"""
# ===== 第三方依赖 =====
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
import requests


# ===== 项目内模块、工具与配置 =====
from rag.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_prompts
from utils.logger_handler import logger
from model.factory import chat_model, hyde_chat_model
from settings import embedding_api_key, embedding_base_url, rerank_model, candidate_k, k, hyde_enabled


def print_prompt(prompt):
    """LCEL 链路中的调试透传节点：原用于打印 prompt，当前原样返回。

    参数：
        prompt: 待透传的 prompt 对象（PromptValue / str 等）。
    返回值：
        与入参完全相同的对象，不做任何修改，保证链路数据不变。
    """
    # print("="*20)
    # print(prompt.to_string())
    # print("="*20)
    pass
    return prompt


class RagSummarizeService(object):
    """RAG 总结服务：编排检索、重排与大模型生成的完整问答流程。

    属性：
        vector_store (VectorStoreService): 向量库服务实例。
        retriever: 默认稠密检索器。
        prompt_text (str): RAG 提示词原始文本。
        prompt_template (PromptTemplate): 由 prompt_text 构建的模板对象。
        model: 生成最终回复的对话大模型。
        hyde_model: 生成“假设性答案”的对话大模型。
        chain: LCEL 生成链（prompt | 透传 | 模型 | 字符串解析器）。
        last_retrieved (list[dict]): 最近一次调用的检索证据（评测用）。
        last_prompt (str): 最近一次调用格式化后的完整 prompt（评测用）。
    """

    def __init__(self):
        """初始化服务：构建向量库、检索器、提示词模板与生成链。

        不接收外部参数，依赖全局 settings 与 model.factory 工厂对象；
        同时初始化评测字段。返回 None（构造方法）。
        """
        # 向量库服务实例，以及其默认的稠密检索器（返回条数取自全局 settings.k）
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        # 加载 RAG 提示词文本，并构建可注入变量的 PromptTemplate
        self.prompt_text = load_rag_prompts()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        # chat_model 负责生成最终回复；hyde_chat_model 负责生成 HyDE 假设性答案
        self.model = chat_model
        self.hyde_model = hyde_chat_model
        # 由 _init_chain 构建的 LCEL 生成链（prompt -> 透传 -> 模型 -> 字符串解析）
        self.chain = self._init_chain()
        # 评测用：最近一次调用的检索证据与最终 prompt。
        # 这里刻意不 import utils.trace，避免 rag 层依赖评测设施；由工具层取走后写入 trace。
        # 单例 + 实例属性 => 仅适用于串行调用，评测 runner 已保证串行。
        self.last_retrieved: list[dict] = []
        self.last_prompt: str = ""

    def _init_chain(self):
        """构建并返回 LCEL 生成链。

        链路：prompt_template | print_prompt（调试透传）| model | StrOutputParser。
        返回值：
            RunnableSequence: 接收 {"input", "context"}、输出回复字符串的可调用链。
        """
        # 用 LCEL 管道符串联：模板渲染 -> print_prompt 调试透传 -> 大模型 -> 输出解析为字符串
        chain = self.prompt_template | print_prompt | self.model | StrOutputParser()
        return chain

    def retriever_docs(self, query: str) -> list[Document]:
        """多路召回 + 重排：为查询取得最相关的参考资料文档。

        流程：
          0. HyDE 生成假设性答案作为检索文本（失败回退原查询）；
          1. 向量召回候选（HyDE 文本 + 原始 query 两路合并，保证可复现）；
          1.5 词法召回兜底，与向量候选按内容去重合并；
          1.8 按块内容排序，锁死 rerank 输入顺序以消除并列分轮转；
          2. 交叉编码器重排（用原始 query 判相关性），取前 k 条；异常回退向量顺序。
        参数：
            query (str): 用户原始提问文本。
        返回值：
            list[Document]: 按相关性排序、用于拼接 prompt 的参考文档列表。
        """
        # 0) HyDE：先用 LLM 生成一段“假设性答案”，用它做检索嵌入，
        #    弥补 bi-encoder 对“抽象问句 vs 密集事实清单”匹配弱的短板。
        #    注意：部分 chat 端点不保证 temperature=0 的确定性（实测同一 query
        #    多次生成的假设文档长度/内容均不同），因此绝不能只靠 HyDE 召回。
        search_text = self._hyde(query) or query
        # 1) 向量召回候选（多取一些，给 reranker 留选择空间）
        candidates = self.vector_store.get_retriever(candidate_k).invoke(search_text)
        # 1.2) 确定性保底：用【原始 query】再向量召回一次（嵌入与检索均为确定操作），
        #      与 HyDE 召回合并。这样即使 HyDE 输出漂移，稳定实体查询也绝不会漏召回，
        #      整体召回结果对“同一 query”变得可复现。
        candidates = self._merge_docs(
            candidates, self.vector_store.get_retriever(candidate_k).invoke(query)
        )
        # 1.5) 词法召回：bi-encoder 对密集事实清单常漏召回，用关键词重叠兜底命中。
        #      与向量候选合并（按内容去重）后统一交给 reranker 定序。
        lex = self.vector_store.lexical_search(query, top_n=10)
        candidates = self._merge_docs(candidates, lex)
        # 1.8) 关键：向量召回在并列分数项上的返回顺序不稳定（集合确定、次序随机），
        #      而 rerank 在并列分时按“输入顺序”做 tie-break，顺序一抖就放大成 top-k 轮转。
        #      在重排前按【块内容】这个对分块唯一且确定的键排序，锁死输入顺序，
        #      保证 rerank 输出可复现。（内容完全相同的极少数重复块，顺序无所谓。）
        candidates.sort(key=lambda d: d.page_content)
        # 2) 交叉编码器重排（用原始 query 判相关性），取前 k 条；失败回退向量顺序。
        return self._rerank(query, candidates, k)

    @staticmethod
    def _merge_docs(a: list[Document], b: list[Document]) -> list[Document]:
        """按对象身份去重合并两个候选列表（保留先到者顺序）。

        以文档对象的 id 判重，b 中未在 a 出现过的文档追加到末尾。
        参数：
            a (list[Document]): 第一批候选（优先保留）。
            b (list[Document]): 第二批候选（仅追加去重后的新文档）。
        返回值：
            list[Document]: 合并去重后的候选列表。
        """
        seen = {id(d) for d in a}
        merged = list(a)
        for d in b:
            if id(d) not in seen:
                seen.add(id(d))
                merged.append(d)
        return merged

    def _hyde(self, query: str) -> str | None:
        """生成假设性答案（Hypothetical Document Embeddings）。

        让 LLM 仅凭自身知识写一段像知识库文档的回答要点（含关键术语），
        用其嵌入去检索，能显著拉近“抽象问题”与“密集事实清单答案块”的距离。
        任何异常都回退到原始 query，不影响主链路。
        参数：
            query (str): 用户原始提问文本。
        返回值：
            str | None: 生成的假设性答案文本；未启用 hyde_enabled 或异常时返回 None。
        """
        if not hyde_enabled:
            return None
        prompt = (
            "你是 OceanBase 向量数据库技术专家。请仅凭你的知识，针对下面的问题写一段"
            "像知识库文档那样的简明回答要点，列出关键术语（如算法名、指标名），不要解释、"
            "不要说“不知道”。问题：\n" + query
        )
        try:
            resp = self.hyde_model.invoke([HumanMessage(content=prompt)])
            text = getattr(resp, "content", None) or str(resp)
            return text.strip() or None
        except Exception as exc:
            logger.warning(f"[hyde] 生成失败，回退原查询: {exc}")
            return None

    @staticmethod
    def _rerank(query: str, docs: list[Document], top_n: int) -> list[Document]:
        """用 SiliconFlow 的 bge-reranker 交叉编码器对候选文档重排。

        基础 bi-encoder 对“问句 vs 密集事实清单”类查询排序偏弱（曾出现无关页
        余弦 0.80 压过答案块 0.40 的情况），交叉编码器做 query-doc 全注意力匹配
        可显著纠正。返回按相关性降序的前 top_n 条；任何异常都回退到原始顺序。
        参数：
            query (str): 用户原始提问，用于判定 query-doc 相关性。
            docs (list[Document]): 待重排的候选文档（输入顺序已锁定）。
            top_n (int): 需要返回的相关文档条数。
        返回值：
            list[Document]: 相关性降序的前 top_n 条；异常时回退为 docs 的前 top_n 条。
        """
        if not docs:
            return docs
        url = f"{embedding_base_url.rstrip('/')}/rerank"
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {embedding_api_key}"},
                json={
                    "model": rerank_model,
                    "query": query,
                    "documents": [d.page_content for d in docs],
                    "top_n": top_n,
                    "return_documents": False,
                },
                timeout=30,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if not results:
                return docs[:top_n]
            # results 已按 relevance_score 降序
            return [docs[r["index"]] for r in results if 0 <= r["index"] < len(docs)][:top_n]
        except Exception as exc:
            logger.warning(f"[rerank] 失败，回退向量排序: {exc}")
            return docs[:top_n]

    def rag_summarize(self, query: str) -> str:
        """RAG 主入口：检索参考资料并调用大模型生成总结回复。

        步骤：
          1. 调用 retriever_docs 取得参考文档；
          2. 把每篇文档格式化为“【参考资料N】”片段，拼接成 context；
          3. 记录 last_retrieved（检索证据）与 last_prompt（最终 prompt）供评测；
          4. 经生成链把 {"input", "context"} 交给大模型并返回其文本回复。
        参数：
            query (str): 用户提问文本。
        返回值：
            str: 大模型基于参考资料生成的总结 / 回复文本。
        """

        # 1) 多路召回 + 重排，取得按相关性排序的参考文档
        context_docs = self.retriever_docs(query)

        # 2) 逐篇编号并格式化为“【参考资料N】”片段，拼接成单个 context 文本
        context = ""
        counter = 0
        for doc in context_docs:
            counter += 1
            context += f"【参考资料{counter}】: 参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"

        # 3) 记录检索证据（块 id / 来源文件名 / 页码 / 内容预览），供上层评测写入 trace
        self.last_retrieved = [
            {
                "chunk_id": str(getattr(doc, "id", "") or ""),
                "source": os.path.basename(str(doc.metadata.get("source", ""))),
                "page": doc.metadata.get("page", ""),
                "preview": doc.page_content,
            }
            for doc in context_docs
        ]
        # 记录格式化后的完整 prompt，供评测核对“真正送入模型的上下文”
        self.last_prompt = self.prompt_template.format(input=query, context=context)

        # 4) 把提问与拼接好的参考资料交给生成链，返回模型的文本回复
        return self.chain.invoke(
            {
                "input": query,
                "context": context,
            }
        )


if __name__ == '__main__':
    # 模块自测入口：构造服务并对示例提问做一次总结，打印回复
    rag = RagSummarizeService()

    print(rag.rag_summarize("我是OceanBase"))
