"""文件处理工具模块"""

import hashlib
import os

from utils.logger_handler import logger
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader


def _resolve_env_placeholder(value: str) -> str:
    if not value:
        return ""
    import re

    pattern = re.compile(r"\$\{([A-Z0-9_]+)\}")
    return pattern.sub(lambda match: os.environ.get(match.group(1), ""), value)


def get_file_sha256_hex(filepath: str):
    """计算文件 SHA-256 哈希，返回 64 位十六进制字符串，失败返回 None。"""
    if not os.path.exists(filepath):
        logger.error(f"[SHA256计算]文件{filepath}不存在")
        return
    if not os.path.isfile(filepath):
        logger.error(f"[SHA256计算]路径{filepath}不是文件")
        return

    sha256_obj = hashlib.sha256()
    chunk_size = 4096

    try:
        # 二进制模式读取，避免文本模式换行符转换影响哈希结果
        with open(filepath, "rb") as f:
            while chunk := f.read(chunk_size):
                sha256_obj.update(chunk)
        return sha256_obj.hexdigest()
    except Exception as e:
        logger.error(f"计算文件{filepath}sha256失败，{str(e)}")
        return None


def listdir_with_allowed_type(path: str, allowed_types: tuple[str]):
    """列出目录下指定后缀的所有文件完整路径，返回元组。"""
    files = []

    if not os.path.isdir(path):
        logger.error(f"[lisdir_with_allowed_type]{path}不是文件夹")
        return tuple()

    for f in os.listdir(path):
        if f.endswith(allowed_types):
            files.append(os.path.join(path, f))

    return tuple(files)


def txt_loader(filepath: str) -> list[Document]:
    """加载 TXT 文件为 Document 列表。"""
    return TextLoader(filepath, encoding="utf-8").load()


def _open_pdf_with_password(filepath: str, passwd=None):
    """打开 PDF，兼容加密 PDF。调用方负责 close。"""
    import fitz

    pdf_doc = fitz.open(filepath)
    if passwd:
        if not pdf_doc.authenticate(passwd):
            logger.warning(f"[PDF加载]{filepath} 密码错误或 PDF 未加密")
    return pdf_doc


_VLM_SYSTEM_PROMPT_DETAILED = """你是一个专业的文档内容提取助手。请仔细分析这张图片中的所有内容，并按以下要求输出：

1. 完整提取所有可见文字，不要遗漏任何内容
2. 保持原文的阅读顺序和段落结构
3. 标题用 Markdown 标题格式（# 一级标题、## 二级标题等）
4. 表格用 Markdown 表格格式输出，确保行列对齐
5. 列表用 Markdown 列表格式（有序或无序）
6. 图片和图表的说明文字也要提取
7. 不要添加任何解释、说明或评论，只输出文档内容本身
8. 如果是双栏排版，按左栏从上到下、再右栏从上到下的顺序提取"""

_VLM_SYSTEM_PROMPT_CONCISE = """你是一个文档内容提取助手。请提取这张图片中的核心文字内容：

1. 提取主要的正文和标题，跳过页眉页脚
2. 保持基本的段落结构
3. 表格用简洁的文字描述
4. 只输出内容，不要额外解释"""


def _get_vlm_prompt(detail_level: str = "detailed") -> str:
    if detail_level == "concise":
        return _VLM_SYSTEM_PROMPT_CONCISE
    return _VLM_SYSTEM_PROMPT_DETAILED


def _call_vlm_for_page(
    image_base64: str,
    *,
    model_name: str,
    api_key: str,
    base_url: str,
    detail_level: str,
) -> str:
    """调用 VLM 模型解析单页图片，返回提取的文本。"""
    import json

    import requests

    prompt = _get_vlm_prompt(detail_level)

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        },
                    },
                ],
            }
        ],
        "max_tokens": 4096,
        "temperature": 0,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers=headers,
            data=json.dumps(payload),
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        logger.error(f"[VLM解析]调用失败：{exc}")
        raise


def pdf_loader(filepath: str, passwd=None) -> list[Document]:
    """用 VLM 视觉大模型解析 PDF，每页返回一个 Document。"""
    import base64
    import os

    from utils.config_handler import chroma_conf

    vlm_config = chroma_conf.get("vlm", {})
    model_name = vlm_config.get("model_name", "qwen-vl-plus")
    detail_level = vlm_config.get("detail_level", "detailed")
    base_url = _resolve_env_placeholder(
        str(vlm_config.get("base_url") or os.environ.get("DASHSCOPE_BASE_URL", ""))
    ).strip()
    api_key = os.environ.get("DASHSCOPE_API_KEY", "")

    if not api_key:
        raise RuntimeError(
            "VLM 解析需要 DASHSCOPE_API_KEY 环境变量，请在 .env 中配置"
        )

    pdf_doc = _open_pdf_with_password(filepath, passwd)
    documents: list[Document] = []

    try:
        total_pages = len(pdf_doc)
        for page_idx in range(total_pages):
            page = pdf_doc[page_idx]
            pix = page.get_pixmap(dpi=200)

            img_bytes = pix.tobytes("png")
            img_b64 = base64.b64encode(img_bytes).decode("utf-8")

            logger.info(
                f"[VLM解析]正在处理 {filepath} 第 {page_idx + 1}/{total_pages} 页"
            )

            page_text = _call_vlm_for_page(
                img_b64,
                model_name=model_name,
                api_key=api_key,
                base_url=base_url,
                detail_level=detail_level,
            )

            documents.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source": filepath,
                        "page": page_idx + 1,
                        "vlm_ocr": True,
                        "vlm_model": model_name,
                    },
                )
            )
    finally:
        pdf_doc.close()

    return documents
