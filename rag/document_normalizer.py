"""RAG 文档清洗与 chunk 元数据绑定。

职责边界：
- loader 负责把文件解析成 LangChain Document。
- splitter 负责切分文本。
- 本模块只做保守清洗、无信息量 chunk 过滤、源数据绑定。
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

from langchain_core.documents import Document


_BLANK_LINE_RE = re.compile(r"\n{3,}")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_SYMBOL_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
_PAGE_NUMBER_RE = re.compile(r"^\s*(?:第\s*\d{1,4}\s*页|-\s*\d{1,4}\s*-|\d{1,4}\s*/\s*\d{1,4})\s*$")
_SINGLE_CJK_LINE_RE = re.compile(r"^[\u4e00-\u9fff]$")


@dataclass(frozen=True)
class ChunkBindingContext:
    """chunk 源数据绑定所需的稳定上下文。"""

    document_id: str
    document_version: str
    source_path: str
    content_hash: str
    parser_version: str
    chunking_version: str
    embedding_model: str
    embedding_version: str


def build_text_hash(text: str) -> str:
    """基于清洗后的 chunk 文本生成短 hash，便于排查重复和内容漂移。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def infer_text_source(metadata: dict) -> str:
    """从 loader metadata 推断文本来源。"""
    if metadata.get("layout_ocr"):
        return "layout_ocr"
    if metadata.get("ocr"):
        return "ocr"
    source = str(metadata.get("source", "")).lower()
    if source.endswith(".pdf"):
        return "layout_ocr"
    if source.endswith(".txt"):
        return "txt"
    return "unknown"


def normalize_document_text(text: str) -> str:
    """页面级清洗：只去噪和规范化，不改写语义。"""
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _join_single_cjk_lines(normalized)

    lines = []
    for raw_line in normalized.split("\n"):
        line = _HORIZONTAL_SPACE_RE.sub(" ", raw_line).strip()
        if not line:
            lines.append("")
            continue
        if _PAGE_NUMBER_RE.match(line):
            continue
        lines.append(line)

    return _BLANK_LINE_RE.sub("\n\n", "\n".join(lines)).strip()


def normalize_chunk_text(text: str) -> str:
    """chunk 级清洗：压缩噪声，保留可检索关键词。"""
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _HORIZONTAL_SPACE_RE.sub(" ", normalized)
    normalized = _BLANK_LINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def normalize_documents(documents: list[Document]) -> list[Document]:
    """清洗 loader 产出的页面级 Document。"""
    normalized_documents: list[Document] = []
    for doc in documents:
        text = normalize_document_text(doc.page_content)
        if not _is_informative_text(text):
            continue
        metadata = dict(doc.metadata)
        metadata.setdefault("text_source", infer_text_source(metadata))
        normalized_documents.append(Document(page_content=text, metadata=metadata))
    return normalized_documents


def normalize_chunks(chunks: list[Document]) -> list[Document]:
    """清洗并过滤 splitter 产出的 chunk。"""
    normalized_chunks: list[Document] = []
    for chunk in chunks:
        text = normalize_chunk_text(chunk.page_content)
        if not _is_informative_text(text):
            continue
        normalized_chunks.append(Document(page_content=text, metadata=dict(chunk.metadata)))
    return normalized_chunks


def bind_chunk_metadata(
    chunks: list[Document],
    *,
    context: ChunkBindingContext,
    build_chunk_id,
) -> tuple[list[Document], list[str]]:
    """给 chunk 绑定稳定源数据，并返回与 Chroma ids 对齐的 chunk_id 列表。"""
    bound_chunks: list[Document] = []
    chunk_ids: list[str] = []

    for idx, chunk in enumerate(chunks):
        chunk_id = build_chunk_id(context.document_id, context.document_version, idx)
        metadata = dict(chunk.metadata)
        metadata.update(
            {
                "chunk_id": chunk_id,
                "document_id": context.document_id,
                "document_version": context.document_version,
                "chunk_index": idx,
                "source_path": context.source_path,
                "content_hash": context.content_hash,
                "chunk_hash": build_text_hash(chunk.page_content),
                "parser_version": context.parser_version,
                "chunking_version": context.chunking_version,
                "embedding_model": context.embedding_model,
                "embedding_version": context.embedding_version,
                "text_source": metadata.get("text_source") or infer_text_source(metadata),
            }
        )
        bound_chunks.append(Document(page_content=chunk.page_content, metadata=metadata))
        chunk_ids.append(chunk_id)

    return bound_chunks, chunk_ids


def _join_single_cjk_lines(text: str) -> str:
    """合并 OCR 常见的单字竖排断行。"""
    lines = text.split("\n")
    result: list[str] = []
    buffer: list[str] = []

    def flush_buffer() -> None:
        if buffer:
            result.append("".join(buffer))
            buffer.clear()

    for line in lines:
        stripped = line.strip()
        if _SINGLE_CJK_LINE_RE.match(stripped):
            buffer.append(stripped)
            continue
        flush_buffer()
        result.append(line)

    flush_buffer()
    return "\n".join(result)


def _is_informative_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if _SYMBOL_ONLY_RE.match(stripped):
        return False
    if len(stripped) <= 1:
        return False
    return True