"""
向量存储服务模块（rag.vector_store）
=====================================

负责把本地知识库文件（txt / pdf）读取、切片、向量化并写入 Chroma 向量库，
同时对外提供两类检索能力：
  - 稠密向量检索：get_retriever，基于 embedding 的语义相似度；
  - 词法检索：lexical_search，基于字符 bigram 重叠的关键词匹配（混合检索兜底）。

增量加载：通过记录已处理文件的 MD5（md5_hex_store）实现去重，避免同一文件被重复写入。
本模块可独立运行（__main__）：加载知识库并执行一次示例检索。
"""

import sys, os, re
from pathlib import Path

# 把项目根目录加入模块搜索路径，保证从任意工作目录运行时都能 import 本地包
sys.path.append(str(Path(__file__).parent.parent))


# ===== 第三方依赖 =====
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter




# from utils.config_handler import chroma_conf
# ===== 项目内工具与配置 =====
from utils.path_tool import get_abs_path
from utils.file_handler import pdf_loader, txt_loader, listdir_with_allowed_type, get_file_md5_hex
from utils.logger_handler import logger


from settings import collection_name, persist_directory, separators, chunk_size, chunk_overlap, k, md5_hex_store, data_path, allow_knowledge_file_type
from model.factory import embed_model


class VectorStoreService:
    """向量库服务：封装 Chroma 的写入、稠密检索与词法检索。

    属性：
        vector_store (Chroma): 向量库实例，负责文档持久化与稠密检索。
        spliter (RecursiveCharacterTextSplitter): 文本切分器，把长文档切成定长块。
        _all_docs (list[Document] | None): 词法检索用的全量文档缓存，惰性加载。
    """

    def __init__(self):
        """初始化向量库服务。

        依据 settings 中的全局配置构建 Chroma 向量库（使用全局 embed_model 作为
        embedding 函数）与文本切分器，并初始化词法检索缓存。
        无外部参数；返回 None（构造方法）。
        """
        # Chroma 向量库：按 collection_name 命名、持久化到 persist_directory 目录，
        # 并用全局 embed_model 作为 embedding 函数，把文档/查询编码为向量
        self.vector_store = Chroma(
            collection_name=collection_name
            ,embedding_function=embed_model
            ,persist_directory=get_abs_path(persist_directory)
        )

        # 递归字符切分器：按 separators 优先级切分，单块不超过 chunk_size，
        # 相邻块保留 chunk_overlap 的重叠，避免切断上下文语义
        self.spliter = RecursiveCharacterTextSplitter(
            separators=separators
            ,chunk_size=chunk_size
            ,chunk_overlap=chunk_overlap
            ,length_function=len,
        )
        self._all_docs = None  # 词法检索用的全量文档缓存，首次需要时加载

    def get_retriever(self, k_override=None):
        """构建 LangChain 稠密检索器（基于向量相似度）。

        参数：
            k_override (int | None): 自定义返回条数；为 None 时使用 settings.k。
        返回值：
            VectorStoreRetriever: 按相似度返回 top-k 文档的检索器对象。
        """
        # as_retriever 生成标准 LangChain 检索器；search_kwargs.k 决定返回的最相似文档条数
        return self.vector_store.as_retriever(search_kwargs={"k": k_override if k_override is not None else k})

    # ------------------------------------------------------------------
    # 词法检索（混合检索用）：bi-encoder 对“密集事实清单”类块常漏召回，
    # 用字符 bigram 重叠做关键词匹配可稳定命中（不依赖 embedding 质量）。
    # ------------------------------------------------------------------
    def _load_all_docs(self) -> list:
        """惰性加载向量库中的全量文档，供词法检索使用。

        首次调用时从 Chroma 读取全部 document 与 metadata 并缓存到 self._all_docs，
        后续调用直接返回缓存，避免重复 I/O。
        返回值：
            list[Document]: 向量库中的全部文档（含 page_content 与 metadata）。
        """
        # 仅首次调用时从 Chroma 读取，之后复用缓存，避免每次词法检索都做全量 I/O
        if self._all_docs is None:
            # 只取文本内容与元数据（不取向量），重建为 Document 对象供词法打分
            data = self.vector_store.get(include=["documents", "metadatas"])
            self._all_docs = [
                Document(page_content=d, metadata=m or {})
                for d, m in zip(data.get("documents", []), data.get("metadatas", []))
            ]
        return self._all_docs

    @staticmethod
    def _bigrams(s: str) -> set:
        """把字符串转成字符二元组（bigram）集合。

        先去除所有空白字符，再取相邻两个字符组成的片段；用于衡量文本间字面重叠
        程度，不依赖 embedding 质量。
        参数：
            s (str): 输入文本。
        返回值：
            set[str]: 所有相邻字符二元组组成的集合；文本长度不足 2 时为空集。
        """
        s = re.sub(r"\s+", "", s)
        return {s[i:i + 2] for i in range(len(s) - 1)}

    @staticmethod
    def _lex_score(query: str, doc: str) -> float:
        """计算 query 与 doc 之间的词法匹配得分。

        得分 = query 与 doc 的 bigram 集合交集大小 / query 的 bigram 集合大小，
        即 query 二元组在 doc 中的“召回率”，取值范围 [0.0, 1.0]。
        参数：
            query (str): 用户查询文本。
            doc (str): 待打分的文档文本。
        返回值：
            float: 词法匹配得分；query 无有效 bigram 时返回 0.0。
        """
        # query 无有效 bigram（如空串或单字符）时无法计算重叠，直接记 0 分
        qb = VectorStoreService._bigrams(query)
        if not qb:
            return 0.0
        db = VectorStoreService._bigrams(doc)
        return len(qb & db) / len(qb)  # query 的 bigram 在 doc 中的召回率

    def lexical_search(self, query: str, top_n: int = 10) -> list:
        """词法检索：按字符 bigram 重叠打分，降序返回最匹配的文档。

        不依赖 embedding，用于 bi-encoder 对“密集事实清单”类内容漏召回时兜底命中；
        得分大于 0 的文档才会被返回。
        参数：
            query (str): 用户查询文本。
            top_n (int): 最多返回的文档条数，默认 10。
        返回值：
            list[Document]: 按词法得分降序排列、最多 top_n 条的文档列表。
        """
        # 惰性加载全量文档，逐篇计算词法得分；仅保留得分 > 0（有字面重叠）的文档
        docs = self._load_all_docs()
        scored = [(self._lex_score(query, d.page_content), d) for d in docs]
        scored = [(s, d) for s, d in scored if s > 0]
        # 按词法得分降序排序，取前 top_n 条文档返回
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:top_n]]

    def load_document(self):
        """从数据目录加载知识库文件，切片后写入向量库（增量、去重）。

        流程：
          1. 扫描 data_path 下允许类型（txt / pdf）的文件；
          2. 计算每个文件的 MD5，与 md5_hex_store 记录比对，已处理则跳过；
          3. 读取文件内容 -> 文本切分 -> 写入 Chroma；
          4. 成功后记录该文件 MD5，避免下次重复加载。
        单个文件读取/写入失败仅记录日志并跳过，不影响其余文件。
        参数：无。
        返回值：None。
        """

        def check_md5_hex(md5_for_check: str):
            """检查指定 md5 是否已写入去重记录文件，用于增量加载判重。

            记录文件不存在时先创建空文件并视为未处理；随后逐行比对已记录的 md5，
            命中即表示该知识库文件已成功加载过，应当跳过。
            参数：
                md5_for_check (str): 待检查的知识库文件 MD5 十六进制字符串。
            返回值：
                bool: True 表示该 md5 已处理（跳过加载），False 表示未处理（需要加载）。
            """
            if not os.path.exists(get_abs_path(md5_hex_store)):
                # 创建文件
                open(get_abs_path(md5_hex_store), "w", encoding="utf-8").close()
                return False            # md5 没处理过

            with open(get_abs_path(md5_hex_store), "r", encoding="utf-8") as f:
                for line in f.readlines():
                    line = line.strip()
                    if line == md5_for_check:
                        return True     # md5 处理过

                return False            # md5 没处理过

        def save_md5_hex(md5_for_check: str):
            """把已成功加载文件的 md5 追加写入去重记录文件，供下次判重。

            参数：
                md5_for_check (str): 已成功写入向量库的知识库文件 MD5 十六进制字符串。
            返回值：无（None）。
            """
            with open(get_abs_path(md5_hex_store), "a", encoding="utf-8") as f:
                f.write(md5_for_check + "\n")

        def get_file_documents(read_path: str):
            """按文件扩展名分发读取器，把知识库文件读成 Document 列表。

            txt -> txt_loader，pdf -> pdf_loader，其余类型返回空列表。
            参数：
                read_path (str): 待读取的知识库文件路径（绝对路径）。
            返回值：
                list[Document]: 读取到的文档列表；不支持的文件类型返回空列表 []。
            """
            if read_path.endswith("txt"):
                return txt_loader(read_path)

            if read_path.endswith("pdf"):
                return pdf_loader(read_path)

            return []

        # 仅扫描 data_path 下允许类型（如 txt / pdf）的知识库文件
        allowed_files_path: list[str] = listdir_with_allowed_type(
            get_abs_path(data_path),
            tuple(allow_knowledge_file_type),
        )

        for path in allowed_files_path:
            # 获取文件的MD5
            md5_hex = get_file_md5_hex(path)

            # 已加载过的文件直接跳过，实现增量加载、避免重复写入向量库
            if check_md5_hex(md5_hex):
                logger.info(f"[加载知识库]{path}内容已经存在知识库内，跳过")
                continue

            try:
                # 按扩展名分发读取器，把文件内容读成 Document 列表
                documents: list[Document] = get_file_documents(path)

                if not documents:
                    logger.warning(f"[加载知识库]{path}内没有有效文本内容，跳过")
                    continue

                # 把整篇文档递归切分为定长、带重叠的块，便于后续按块检索
                split_document: list[Document] = self.spliter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后没有有效文本内容，跳过")
                    continue

                # 将内容存入向量库
                self.vector_store.add_documents(split_document)

                # 记录这个已经处理好的文件的md5，避免下次重复加载
                save_md5_hex(md5_hex)

                logger.info(f"[加载知识库]{path} 内容加载成功")
            except Exception as e:
                # exc_info为True会记录详细的报错堆栈，如果为False仅记录报错信息本身
                logger.error(f"[加载知识库]{path}加载失败：{str(e)}", exc_info=True)
                continue


if __name__ == '__main__':
    # 模块自测入口：加载知识库，并对示例问题做一次稠密检索，打印命中内容
    vs = VectorStoreService()
    vs.load_document()
    retriever = vs.get_retriever()
    res = retriever.invoke("湖库一体方案")
    for r in res:
        print(r.page_content)
        print("-"*20)


