"""RAG 向量存储服务。

职责边界：
- Chroma 只负责向量数据的写入、删除和检索。
- DocumentRegistryStore 负责记录文档处理状态、处理参数版本和重复文档关系。
- 本模块负责把“文件扫描 → 内容哈希 → 文档解析 → 分片 → 向量写入 → registry 更新”串成幂等流程。
"""

from __future__ import annotations
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import hashlib

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import embed_model
from rag.document_normalizer import (
    ChunkBindingContext,
    bind_chunk_metadata,
    normalize_chunks,
    normalize_documents,
)
from rag.document_registry import (
    DocumentRegistryStore,
    EMBEDDING_VERSION,
    PARSER_VERSION,
    build_chunking_version,
    canonicalize_source_path,
)
from utils.config_handler import chroma_conf, rag_conf
from utils.file_handler import (
    get_file_sha256_hex,
    listdir_with_allowed_type,
    pdf_loader,
    txt_loader,
)
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


def build_document_id(source_path: str) -> str:
    """基于规范化来源路径生成稳定 document_id。"""
    canonical_path = canonicalize_source_path(source_path)
    digest = hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()
    return f"doc_{digest[:32]}"


def build_document_version(
    *,
    content_hash: str,
    parser_version: str,
    chunking_version: str,
    embedding_model: str,
    embedding_version: str,
) -> str:
    """生成一次入库版本号；内容或处理参数任一变化都会得到新版本。"""
    raw = "|".join(
        [content_hash, parser_version, chunking_version, embedding_model, embedding_version]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_chunk_id(document_id: str, document_version: str, chunk_index: int) -> str:
    """生成稳定且版本隔离的 chunk_id。"""
    return f"{document_id}_v_{document_version}_chunk_{chunk_index:05d}"


class VectorStoreService:
    """向量库服务：负责 RAG 文档增量入库和检索器创建。"""

    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embed_model,
            persist_directory=get_abs_path(chroma_conf["persist_directory"]),
        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )
        self.registry = DocumentRegistryStore()
        self.parser_version = self._build_parser_signature()
        self.chunking_version = build_chunking_version(
            chunk_size=int(chroma_conf["chunk_size"]),
            chunk_overlap=int(chroma_conf["chunk_overlap"]),
            separators=list(chroma_conf["separators"]),
        )
        self.embedding_model_name = self._resolve_embedding_model_name()
        self.embedding_version = EMBEDDING_VERSION

    def get_retriever(self):
        """获取向量检索器对象。

        检索条数 k 的读取优先级（修复 P2：让 rag.top_k 真正生效）：
            1. 优先读取 rag_conf["rag"]["top_k"]（新配置，面向 RAG 召回策略）
            2. 读不到则回退到 chroma_conf["k"]（旧配置，保持向后兼容）

        为什么把 top_k 放在 rag.yml 而不是 chroma.yml：
            k 属于「RAG 召回策略」而不是「向量库参数」，与 max_context_tokens 是配套的，
            放在 rag.yml 里便于一起调整（先按 top_k 扩大召回池，再按 token 预算裁剪）。
        """
        rag_config = rag_conf.get("rag", {})
        top_k = rag_config.get("top_k")
        if top_k is None or top_k <= 0:
            top_k = chroma_conf["k"]
        return self.vector_store.as_retriever(search_kwargs={"k": int(top_k)})

    @staticmethod
    def _build_parser_signature() -> str:
        vlm_model = chroma_conf.get("vlm", {}).get("model_name", "qwen-vl-ocr")
        return f"{PARSER_VERSION};pdf_loader=vlm;vlm_model={vlm_model};normalizer=1.0"

    @staticmethod
    def _resolve_embedding_model_name() -> str:
        return str(
            getattr(embed_model, "model", None)
            or rag_conf.get("embedding_model_name")
            or chroma_conf.get("embedding_model_name")
            or "unknown"
        )

    @staticmethod
    def _get_file_documents(read_path: str) -> list[Document]:
        suffix = read_path.lower()
        if suffix.endswith(".txt"):
            return txt_loader(read_path)
        if suffix.endswith(".pdf"):
            return pdf_loader(read_path)
        return []

    def _same_processing_signature(self, record: dict | None, *, content_hash: str) -> bool:
        if not record:
            return False
        return (
            record.get("content_hash") == content_hash
            and record.get("parser_version") == self.parser_version
            and record.get("chunking_version") == self.chunking_version
            and record.get("embedding_model") == self.embedding_model_name
            and record.get("embedding_version") == self.embedding_version
        )

    def _can_skip(self, record: dict | None, *, content_hash: str) -> bool:
        if not self._same_processing_signature(record, content_hash=content_hash):
            return False
        status = record.get("status")
        if status == "active":
            return True
        if status != "duplicate":
            return False

        duplicate_of = record.get("duplicate_of")
        if not duplicate_of:
            return False
        canonical_record = self.registry.find_by_document_id(str(duplicate_of))
        return bool(canonical_record and canonical_record.get("status") == "active")

    def _chunk_ids_by_document_id(self, document_id: str) -> set[str]:
        try:
            existing = self.vector_store.get(where={"document_id": document_id})
            return set(existing.get("ids", []) or [])
        except Exception as exc:
            logger.error(
                f"[加载知识库]查询 document_id={document_id} 的分片失败：{exc}",
                exc_info=True,
            )
            raise RuntimeError(f"查询旧分片失败：{document_id}") from exc

    def _delete_chunk_ids(self, chunk_ids: set[str] | list[str]) -> int:
        ids = list(chunk_ids)
        if not ids:
            return 0
        try:
            self.vector_store.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            logger.error(f"[加载知识库]删除分片失败：{exc}", exc_info=True)
            raise RuntimeError("删除向量分片失败") from exc

    def _delete_chunks_by_document_id(self, document_id: str) -> int:
        ids_to_delete = self._chunk_ids_by_document_id(document_id)
        deleted = self._delete_chunk_ids(ids_to_delete)
        if deleted:
            logger.info(
                f"[加载知识库]清理 document_id={document_id} 的分片，共删除 {deleted} 条"
            )
        return deleted

    def _delete_chunks_except(self, document_id: str, keep_ids: set[str]) -> int:
        existing_ids = self._chunk_ids_by_document_id(document_id)
        stale_ids = existing_ids - keep_ids
        deleted = self._delete_chunk_ids(stale_ids)
        if deleted:
            logger.info(
                f"[加载知识库]清理 document_id={document_id} 的旧版本分片，共删除 {deleted} 条"
            )
        return deleted

    def _mark_duplicate_document(
        self,
        *,
        source_path: str,
        document_id: str,
        content_hash: str,
        equivalent_record: dict,
        existing_record: dict | None,
    ) -> None:
        if existing_record and existing_record.get("status") == "active":
            self._delete_chunks_by_document_id(str(existing_record["document_id"]))

        self.registry.upsert_document(
            document_id=document_id,
            source_path=source_path,
            content_hash=content_hash,
            parser_version=self.parser_version,
            chunking_version=self.chunking_version,
            embedding_model=self.embedding_model_name,
            embedding_version=self.embedding_version,
            chunk_count=0,
            status="duplicate",
            duplicate_of=str(equivalent_record["document_id"]),
        )
        logger.info(
            f"[加载知识库]{source_path} 与 {equivalent_record['source_path']} 内容等价，"
            f"标记为 duplicate_of={equivalent_record['document_id']}，跳过重复向量入库"
        )

    def _rollback_new_chunks(self, chunk_ids: list[str]) -> None:
        try:
            self._delete_chunk_ids(set(chunk_ids))
        except Exception:
            logger.warning("[加载知识库]回滚新分片失败，可能需要人工清理 Chroma", exc_info=True)

    def _mark_failed_if_needed(
        self,
        *,
        document_id: str,
        source_path: str,
        content_hash: str,
        existing_record: dict | None,
    ) -> None:
        if existing_record and existing_record.get("status") == "active":
            return
        self.registry.upsert_document(
            document_id=document_id,
            source_path=source_path,
            content_hash=content_hash,
            parser_version=self.parser_version,
            chunking_version=self.chunking_version,
            embedding_model=self.embedding_model_name,
            embedding_version=self.embedding_version,
            chunk_count=0,
            status="failed",
            duplicate_of=None,
        )

    def load_document(self) -> None:
        """扫描知识文件并执行幂等增量入库。"""
        allowed_files_path: list[str] = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"]),
        )

        for raw_path in allowed_files_path:
            source_path = canonicalize_source_path(raw_path)
            content_hash = get_file_sha256_hex(raw_path)
            if not content_hash:
                logger.warning(f"[加载知识库]{raw_path} 哈希计算失败，跳过")
                continue

            document_id = build_document_id(source_path)
            existing = self.registry.find_by_source_path(source_path)

            if self._can_skip(existing, content_hash=content_hash):
                logger.info(
                    f"[加载知识库]{source_path} 内容和处理参数均无变化（document_id={document_id}），跳过"
                )
                continue

            try:
                equivalent = self.registry.find_active_equivalent_document(
                    content_hash=content_hash,
                    parser_version=self.parser_version,
                    chunking_version=self.chunking_version,
                    embedding_model=self.embedding_model_name,
                    embedding_version=self.embedding_version,
                    exclude_source_path=source_path,
                )
                if equivalent and equivalent.get("document_id") != document_id:
                    self._mark_duplicate_document(
                        source_path=source_path,
                        document_id=document_id,
                        content_hash=content_hash,
                        equivalent_record=equivalent,
                        existing_record=existing,
                    )
                    continue

                documents = normalize_documents(self._get_file_documents(raw_path))
                if not documents:
                    logger.warning(f"[加载知识库]{source_path} 清洗后没有有效文本内容，跳过")
                    self._mark_failed_if_needed(
                        document_id=document_id,
                        source_path=source_path,
                        content_hash=content_hash,
                        existing_record=existing,
                    )
                    continue

                split_document = normalize_chunks(self.spliter.split_documents(documents))
                if not split_document:
                    logger.warning(f"[加载知识库]{source_path} 分片清洗后没有有效文本内容，跳过")
                    self._mark_failed_if_needed(
                        document_id=document_id,
                        source_path=source_path,
                        content_hash=content_hash,
                        existing_record=existing,
                    )
                    continue

                document_version = build_document_version(
                    content_hash=content_hash,
                    parser_version=self.parser_version,
                    chunking_version=self.chunking_version,
                    embedding_model=self.embedding_model_name,
                    embedding_version=self.embedding_version,
                )
                split_document, chunk_ids = bind_chunk_metadata(
                    split_document,
                    context=ChunkBindingContext(
                        document_id=document_id,
                        document_version=document_version,
                        source_path=source_path,
                        content_hash=content_hash,
                        parser_version=self.parser_version,
                        chunking_version=self.chunking_version,
                        embedding_model=self.embedding_model_name,
                        embedding_version=self.embedding_version,
                    ),
                    build_chunk_id=build_chunk_id,
                )

                try:
                    batch_size = 10
                    for i in range(0, len(split_document), batch_size):
                        self.vector_store.add_documents(
                            split_document[i : i + batch_size],
                            ids=chunk_ids[i : i + batch_size],
                        )

                    self._delete_chunks_except(document_id, set(chunk_ids))

                    self.registry.upsert_document(
                        document_id=document_id,
                        source_path=source_path,
                        content_hash=content_hash,
                        parser_version=self.parser_version,
                        chunking_version=self.chunking_version,
                        embedding_model=self.embedding_model_name,
                        embedding_version=self.embedding_version,
                        chunk_count=len(split_document),
                        status="active",
                        duplicate_of=None,
                    )
                except Exception:
                    self._rollback_new_chunks(chunk_ids)
                    raise

                logger.info(
                    f"[加载知识库]{source_path} 加载成功，共 {len(split_document)} 个分片"
                    f"（document_id={document_id}, version={document_version}）"
                )
            except Exception as exc:
                logger.error(f"[加载知识库]{source_path} 加载失败：{exc}", exc_info=True)
                self._mark_failed_if_needed(
                    document_id=document_id,
                    source_path=source_path,
                    content_hash=content_hash,
                    existing_record=existing,
                )
                continue


if __name__ == "__main__":
    vs = VectorStoreService()
    vs.load_document()
    retriever = vs.get_retriever()
    print(retriever.invoke("我要去上海旅游"))