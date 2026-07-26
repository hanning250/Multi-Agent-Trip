"""
文件处理工具模块
================

本模块封装了项目中常用的文件处理相关工具函数，主要包括：
    - get_file_sha256_hex     : 分块读取文件并计算 SHA-256 哈希值（用于知识库文件去重和文档注册）
    - listdir_with_allowed_type: 列出指定目录下特定后缀类型的所有文件
    - layout_pdf_loader       : 使用 PP-Structure 对 PDF 做版面分析并提取结构化文本
    - txt_loader              : 使用 LangChain 的 TextLoader 加载 TXT 文本文件为 Document 列表

应用场景：
    在构建 RAG 知识库时，需要：
    1. 扫描目录下所有的 PDF/TXT 文档（使用 listdir_with_allowed_type）
    2. 计算文件 SHA-256 判断文件内容是否变化、避免重复添加（使用 get_file_sha256_hex）
    3. 将文档内容加载为 LangChain 可处理的 Document 对象（使用 layout_pdf_loader / txt_loader）
"""

# os 模块：提供文件路径、文件存在性判断等操作系统相关功能
# hashlib 模块：提供 MD5、SHA 等哈希（摘要）算法实现
import hashlib
import os

# 导入项目中统一的日志记录器，用于输出错误/调试信息
from utils.logger_handler import logger

# 导入 LangChain 框架的 Document 数据类
# Document 是 LangChain 中文档处理的基础数据结构，包含 page_content（内容）和 metadata（元数据）两个字段
from langchain_core.documents import Document
# 导入 LangChain 社区提供的文档加载器
# TextLoader 用于读取纯文本文件
from langchain_community.document_loaders import TextLoader


def get_file_sha256_hex(filepath: str):
    """
    计算指定文件的 SHA-256 哈希值，并以十六进制字符串形式返回。

    为什么使用 SHA-256 而不是 MD5？
        - MD5 已被证明存在碰撞漏洞（不同内容可能算出相同 MD5），不适合用于内容校验
        - SHA-256 是目前行业推荐的安全哈希算法，输出 64 位十六进制，碰撞概率可以忽略
        在知识库系统中，通过 SHA-256 可以唯一标识一个文件的内容：
        - 两个不同路径但内容相同的文件，SHA-256 相同 → 视为重复文件
        - 文件内容稍有修改，SHA-256 就会完全不同 → 可判断文件是否已更新

    为什么采用分块读取（而不是一次性读入内存）？
        如果直接 `f.read()` 一次性读入整个文件：
        - 处理 GB 级的大文件时，会占用大量内存，甚至导致程序崩溃（OOM）
        - 分块读取每次只加载一小块数据，内存占用恒定（本函数使用 4KB 分块）
        对于 SHA-256 这种流式哈希算法，update() 方法支持增量更新，最终结果与一次性读取完全一致。

    参数说明：
        filepath (str): 要计算 SHA-256 的文件的完整路径

    返回值：
        str  : 64 位十六进制 SHA-256 字符串（小写）
        None : 文件不存在、路径不是文件、或读取过程中发生异常时返回
    """
    # ========== 第一步：参数校验 ==========
    # 判断文件路径是否真实存在
    if not os.path.exists(filepath):
        logger.error(f"[SHA256计算]文件{filepath}不存在")
        return
    # 判断路径是否为文件（而不是目录/快捷方式等）
    if not os.path.isfile(filepath):
        logger.error(f"[SHA256计算]路径{filepath}不是文件")
        return

    # ========== 第二步：初始化 SHA-256 对象 ==========
    # hashlib.sha256() 创建一个 SHA-256 哈希计算器实例
    sha256_obj = hashlib.sha256()
    # 每块读取 4KB = 4096 字节
    # 为什么是 4KB？这是磁盘文件系统的常见块大小，读写效率较高；同时大小适中，内存占用极低
    chunk_size = 4096

    try:
        # ========== 第三步：分块读取并更新 SHA-256 ==========
        # 注意：必须以二进制模式 "rb" 打开文件
        #       如果用文本模式 "r" 打开，换行符等会被 Python 自动转换，
        #       导致读取到的内容与文件实际字节不一致，SHA-256 计算结果就会出错。
        with open(filepath, "rb") as f:
            # 使用海象运算符 := 边读取边赋值
            # f.read(chunk_size) 读取最多 chunk_size 字节
            #   - 读到数据时，chunk 不为空，while 条件为 True，进入循环
            #   - 读到文件末尾时，返回空字节串 b""，while 条件为 False，循环结束
            while chunk := f.read(chunk_size):
                # 将当前分块的数据喂给 SHA-256 计算器（增量更新哈希值）
                sha256_obj.update(chunk)

        # ========== 第四步：获取最终的 SHA-256 十六进制字符串 ==========
        # hexdigest() 返回小写的 64 位十六进制字符串
        sha256_hex = sha256_obj.hexdigest()
        return sha256_hex
    except Exception as e:
        # 捕获读取过程中的所有异常（例如文件被占用、权限不足等）
        # 记录错误日志并返回 None，避免整个程序崩溃
        logger.error(f"计算文件{filepath}sha256失败，{str(e)}")
        return None

def listdir_with_allowed_type(path: str, allowed_types: tuple[str]):
    """
    列出指定目录下，后缀名符合要求的所有文件的完整路径。

    参数说明：
        path (str)         : 目标文件夹的路径
        allowed_types (tuple[str]): 允许的文件后缀元组，例如 (".pdf", ".txt")
                                    注意：必须以英文点 "." 开头，且均为小写

    返回值：
        tuple[str]: 符合条件的文件完整路径组成的元组（例如：("C:/a.pdf", "C:/b.txt")）
                    如果传入的 path 不是目录，则返回空元组。

    使用示例：
        pdf_and_txt = listdir_with_allowed_type("./docs", (".pdf", ".txt"))
    """
    # 用于存放符合条件的文件路径
    files = []

    # 参数校验：判断给定路径是否为一个有效的目录
    if not os.path.isdir(path):
        logger.error(f"[lisdir_with_allowed_type]{path}不是文件夹")
        return tuple()

    # 遍历目录下的每一项（文件和子目录都会被列出）
    for f in os.listdir(path):
        # 注意：os.listdir 只返回文件名（如 "report.pdf"），不是完整路径
        #       因此需要用 os.path.join(path, f) 拼接出完整路径

        # str.endswith() 支持传入一个元组，只要匹配其中任意一个后缀即返回 True
        if f.endswith(allowed_types):
            # os.path.join 会自动处理路径分隔符（Windows 下是 \，Linux 下是 /）
            files.append(os.path.join(path, f))

    # 最终转为元组返回（元组是不可变的，可避免外部误修改返回结果）
    return tuple(files)


def txt_loader(filepath: str) -> list[Document]:
    """
    使用 LangChain 的 TextLoader 加载纯文本（TXT）文件，返回 Document 列表。

    说明：
        整个 TXT 文件通常会被转为一个 Document 对象（返回的列表长度一般为 1）。

    参数说明：
        filepath (str): TXT 文件的完整路径

    返回值：
        list[Document]: LangChain Document 对象组成的列表
    """
    # 指定使用 UTF-8 编码读取文件，避免中文乱码问题
    return TextLoader(filepath, encoding="utf-8").load()


# ======================================================================
# OCR 相关：处理扫描版 / 图片型 PDF
# ======================================================================
# PaddleOCR 模型加载较慢（首次约数秒），用模块级变量缓存实例避免重复加载
_paddle_ocr_instance = None


def _open_pdf_with_password(filepath: str, passwd=None):
    """打开 PDF 文件，兼容加密 PDF。

    PyMuPDF 的 fitz.open() 不直接接收 password 参数，
    加密 PDF 需要先 open 再调用 doc.authenticate(passwd)。
    未加密 PDF 传 passwd 也不会有副作用（authenticate 返回 0 但不报错）。

    :return: 打开后的 Document 对象（调用方负责 close）
    """
    import fitz  # PyMuPDF

    pdf_doc = fitz.open(filepath)
    if passwd:
        # authenticate 返回非零表示密码正确，返回 0 表示密码错误
        # 即使密码错误也不会抛异常，但后续读取会失败，这里给出明确日志
        if not pdf_doc.authenticate(passwd):
            logger.warning(f"[PDF加载]{filepath} 密码错误或 PDF 未加密")
    return pdf_doc


def _get_paddle_ocr():
    """懒加载 PaddleOCR 实例（单例）。

    放在函数内 import 是为了让「未启用 OCR 的场景」不需要安装 paddleocr；
    只有真正调用 OCR 时才会触发 import 和模型加载。
    """
    global _paddle_ocr_instance
    if _paddle_ocr_instance is None:
        # 懒加载：仅在实际需要 OCR 时才 import，避免启动阶段拖慢
        from paddleocr import PaddleOCR

        # use_angle_cls=True：识别带角度/旋转的文字
        # lang="ch"：中英文混合模型，适合旅游攻略类资料
        # show_log=False：关闭 PaddleOCR 自身的日志输出，保持项目日志干净
        _paddle_ocr_instance = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
    return _paddle_ocr_instance


def ocr_pdf_loader(filepath: str, passwd=None) -> list[Document]:
    """
    用 PaddleOCR 识别 PDF 每一页的文字，返回 Document 列表。

    适用场景：扫描版 / 图片型 PDF，普通文本提取无法直接获得可用文字时使用。
    处理流程：
        1. 用 PyMuPDF（fitz）把每页 PDF 渲染为图片（dpi=200）
        2. 把图片字节转为 numpy 数组（PaddleOCR 接受 numpy 输入）
        3. 调用 PaddleOCR 识别文字，按行拼接成一页的文本
        4. 每一页封装为一个 Document，metadata 标记 ocr=True

    参数说明：
        filepath (str): PDF 文件的完整路径
        passwd (str)  : 加密 PDF 的打开密码，无密码时省略或传 None

    返回值：
        list[Document]: 每页对应一个 Document，page_content 为该页 OCR 识别的文本
    """
    # 懒加载：仅在调用 OCR 时才 import 这些库
    import fitz  # PyMuPDF
    import numpy as np

    ocr = _get_paddle_ocr()

    # 打开 PDF（支持密码）
    pdf_doc = _open_pdf_with_password(filepath, passwd)
    documents: list[Document] = []

    try:
        for page_idx in range(len(pdf_doc)):
            page = pdf_doc[page_idx]
            # dpi=200 兼顾清晰度与速度：太低识别率下降，太高渲染慢
            pix = page.get_pixmap(dpi=200)

            # 把 pixmap 的原始像素数据转为 numpy 数组
            # pix.samples 是连续的字节序列，shape 为 (height, width, n_channels)
            img = np.frombytes(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            # PaddleOCR 期望 3 通道 RGB，这里统一通道数
            if pix.n == 4:  # RGBA → RGB
                img = img[:, :, :3]
            elif pix.n == 1:  # 灰度 → 三通道复制
                img = np.stack([img[:, :, 0]] * 3, axis=-1)

            # 调用 PaddleOCR 识别整页文字
            # 返回结构：[[box, (text, score)], ...]；空页或识别失败可能返回 None
            result = ocr.ocr(img, cls=True)
            page_text = ""
            if result and result[0]:
                for line in result[0]:
                    # line 形如 [box, (text, confidence)]
                    page_text += line[1][0] + "\n"

            documents.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source": filepath,
                        "page": page_idx + 1,
                        "ocr": True,  # 标记该页内容由 OCR 生成
                    },
                )
            )
    finally:
        pdf_doc.close()

    return documents


# ======================================================================
# 版面分析 OCR（PP-Structure）：处理图文混排 PDF
# ======================================================================
# PP-Structure 模型比纯 OCR 更大，首次加载更慢，单独缓存
_paddle_structure_instance = None


def _get_paddle_structure():
    """懒加载 PPStructure 实例（单例）。

    PPStructure = 版面分析 + OCR + 表格识别，适合图文混排 PDF。
    放在函数内 import 避免未使用时的启动开销。
    """
    global _paddle_structure_instance
    if _paddle_structure_instance is None:
        from paddleocr import PPStructure

        # lang="ch"：中英文混合模型
        # show_log=False：关闭 PaddleOCR 自身日志
        _paddle_structure_instance = PPStructure(
            show_log=False,
            lang="ch",
        )
    return _paddle_structure_instance


def _html_table_to_markdown(html: str) -> str:
    """把 HTML 表格转成 Markdown 表格（轻量实现，满足旅游攻略常见场景）。

    只用 Python 内置的 html.parser，不额外依赖 bs4。
    支持简单的 <table><tr><th>/<td> 结构。
    """
    from html.parser import HTMLParser

    rows: list[list[str]] = []
    current_row: list[str] | None = None
    current_cell: list[str] | None = None
    in_cell = False

    class TableParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows: list[list[str]] = []
            self.current_row: list[str] | None = None
            self.current_cell_parts: list[str] = []
            self.in_cell = False

        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self.current_row = []
            elif tag in ("td", "th"):
                self.current_cell_parts = []
                self.in_cell = True

        def handle_endtag(self, tag):
            if tag in ("td", "th"):
                if self.current_row is not None:
                    cell_text = "".join(self.current_cell_parts).strip()
                    self.current_row.append(cell_text)
                self.in_cell = False
                self.current_cell_parts = []
            elif tag == "tr":
                if self.current_row is not None:
                    self.rows.append(self.current_row)
                self.current_row = None

        def handle_data(self, data):
            if self.in_cell:
                self.current_cell_parts.append(data)

    parser = TableParser()
    parser.feed(html)
    rows = parser.rows

    if not rows:
        return ""
    if len(rows) == 1:
        return " | ".join(rows[0]) + "\n"

    # 第一行作表头，第二行加分隔线
    header = rows[0]
    sep = ["---"] * len(header)
    body = rows[1:]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in body:
        # 列数补齐
        if len(row) < len(header):
            row = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(row[: len(header)]) + " |")
    return "\n".join(lines) + "\n"


def _structure_result_to_text(regions: list[dict]) -> str:
    """把 PP-Structure 的版面分析结果按阅读顺序拼接成文本。

    版面区域类型（PaddleOCR PP-Structure 常见输出）：
        - title       : 标题 → 加 "# " 前缀，便于检索时识别结构
        - text        : 正文段落 → 直接拼接
        - table       : 表格 → 转 Markdown 表格
        - figure      : 图片 → 跳过（当前不引入 VLM）
        - figure_caption : 图注 → 保留（含图片说明文字，检索价值高）
        - header / footer : 页眉页脚 → 跳过（多为页码、章节名，干扰检索）
        - reference / equation : 引用/公式 → 保留文字内容

    阅读顺序（支持双栏）：
        1. 先过滤掉 figure / header / footer
        2. 判断是否双栏：用页面宽度中点分，左右两栏都至少有 2 个区域才算双栏
        3. 跨栏元素（标题，x 范围横跨左右栏）：按 y 单独插入，不归入任何一栏
        4. 双栏：左栏全部（按 y 排序） + 右栏全部（按 y 排序）
        5. 单栏：所有区域按 (y, x) 排序
    """
    if not regions:
        return ""

    # 第一步：过滤掉不需要的区域，剩下的进入排序
    # figure / header / footer 直接跳过，不参与排序
    valid_regions: list[dict] = []
    for region in regions:
        rtype = region.get("type", "text")
        if rtype in ("figure", "header", "footer"):
            continue
        valid_regions.append(region)

    if not valid_regions:
        return ""

    # 第二步：计算页面宽度（用所有区域 x2 的最大值近似）
    max_x2 = max(
        (region.get("bbox", [0, 0, 0, 0])[2] for region in valid_regions),
        default=1,
    )
    mid_x = max_x2 / 2

    # 第三步：分栏
    # 跨栏元素：x1 < 0.1*max_x2 且 x2 > 0.9*max_x2（横跨整页，多为标题/分隔）
    # 左栏：中心 x < mid_x
    # 右栏：中心 x >= mid_x
    cross_column: list[dict] = []  # 跨栏元素
    left_column: list[dict] = []
    right_column: list[dict] = []
    for region in valid_regions:
        bbox = region.get("bbox", [0, 0, 0, 0])
        x1, _, x2, _ = bbox
        center_x = (x1 + x2) / 2

        # 跨栏判断：x 范围几乎横跨整页
        is_cross = (x1 < 0.1 * max_x2) and (x2 > 0.9 * max_x2)
        if is_cross:
            cross_column.append(region)
        elif center_x < mid_x:
            left_column.append(region)
        else:
            right_column.append(region)

    # 第四步：判断是否双栏
    # 启发式：左右两栏都至少有 2 个区域，才认为是双栏排版
    # 否则按单栏处理（避免误判单栏但内容偏左/偏右的情况）
    is_two_column = len(left_column) >= 2 and len(right_column) >= 2

    def y_sort_key(region: dict):
        """栏内排序：按 y 从上到下，y 接近时按 x 从左到右。"""
        bbox = region.get("bbox", [0, 0, 0, 0])
        x1, y1 = bbox[0], bbox[1]
        return (int(y1) // 20, x1)

    # 第五步：按阅读顺序排列
    if is_two_column:
        cross_column.sort(key=y_sort_key)
        left_column.sort(key=y_sort_key)
        right_column.sort(key=y_sort_key)

        def region_top(region: dict) -> float:
            return float(region.get("bbox", [0, 0, 0, 0])[1])

        def append_columns_before(limit_y: float, ordered: list[dict]) -> None:
            """把 limit_y 之前的左右栏内容按左栏→右栏写入 ordered。"""
            nonlocal left_column, right_column
            left_before = [region for region in left_column if region_top(region) < limit_y]
            right_before = [region for region in right_column if region_top(region) < limit_y]
            ordered.extend(left_before)
            ordered.extend(right_before)
            left_column = [region for region in left_column if region_top(region) >= limit_y]
            right_column = [region for region in right_column if region_top(region) >= limit_y]

        ordered_regions: list[dict] = []
        for cross_region in cross_column:
            append_columns_before(region_top(cross_region), ordered_regions)
            ordered_regions.append(cross_region)
        ordered_regions.extend(left_column)
        ordered_regions.extend(right_column)
    else:
        # 单栏：所有区域按 (y, x) 排序
        ordered_regions = sorted(valid_regions, key=y_sort_key)

    # 第六步：按顺序拼接文本
    parts: list[str] = []
    for region in ordered_regions:
        rtype = region.get("type", "text")
        res = region.get("res")

        # 跳过无内容的区域
        if not res:
            continue

        # —— 标题 ——
        if rtype == "title":
            text = _extract_text_from_region(res)
            if text:
                parts.append(f"\n# {text}\n")

        # —— 正文 ——
        elif rtype in ("text", "reference", "figure_caption"):
            text = _extract_text_from_region(res)
            if text:
                parts.append(text + "\n")

        # —— 表格 ——
        elif rtype == "table":
            # res 中一般含 html 字段（表格的 HTML 结构）
            html = ""
            if isinstance(res, dict):
                html = res.get("html", "")
            elif isinstance(res, list):
                # 某些版本把每行单独返回，退化为文本拼接
                html = ""
            if html:
                md_table = _html_table_to_markdown(html)
                if md_table:
                    parts.append("\n" + md_table + "\n")
            else:
                text = _extract_text_from_region(res)
                if text:
                    parts.append(text + "\n")

        # —— 其他类型：兜底保留文字 ——
        else:
            text = _extract_text_from_region(res)
            if text:
                parts.append(text + "\n")

    return "\n".join(parts)


def _extract_text_from_region(res) -> str:
    """从版面区域的 res 字段里提取纯文本。

    res 可能的格式：
        - 列表：每个元素是一行，形如 {"text": "xxx"} 或 {"transcription": "xxx"}
        - 字典：含 text 或 lines 字段
        - 字符串：直接就是文字
    """
    if not res:
        return ""
    if isinstance(res, str):
        return res.strip()
    if isinstance(res, dict):
        if "text" in res:
            return str(res["text"]).strip()
        if "transcription" in res:
            return str(res["transcription"]).strip()
        if "lines" in res and isinstance(res["lines"], list):
            lines = []
            for line in res["lines"]:
                if isinstance(line, dict):
                    t = line.get("text") or line.get("transcription") or ""
                    if t:
                        lines.append(str(t).strip())
                elif isinstance(line, str):
                    lines.append(line.strip())
            return "\n".join(lines)
    if isinstance(res, list):
        lines = []
        for item in res:
            if isinstance(item, dict):
                t = item.get("text") or item.get("transcription") or ""
                if t:
                    lines.append(str(t).strip())
            elif isinstance(item, str):
                lines.append(item.strip())
            elif isinstance(item, list) and len(item) >= 2:
                # 旧格式：[box, (text, score)]
                if isinstance(item[1], (list, tuple)):
                    lines.append(str(item[1][0]).strip())
        return "\n".join(lines)
    return ""


def layout_pdf_loader(filepath: str, passwd=None) -> list[Document]:
    """
    用 PaddleOCR 的 PP-Structure 做版面分析，识别图文混排 PDF 的文字。

    适用场景：
        - 图文混排 PDF（文字 + 图片 + 表格 + 标题混在一起）
        - 扫描版 PDF（纯图片，没有文字层）
        - 含表格、双栏排版的旅游攻略类资料

    处理流程：
        1. PyMuPDF 把每页 PDF 渲染为图片（dpi=200）
        2. PP-Structure 做版面分析，识别出标题/正文/表格/图片/图注等区域
        3. 按阅读顺序（从上到下、从左到右）拼接成结构化文本
        4. 表格自动转成 Markdown 格式，便于后续检索和 LLM 理解
        5. 每页封装为一个 Document，metadata 标记 layout_ocr=True

    参数说明：
        filepath (str): PDF 文件的完整路径
        passwd (str)  : 加密 PDF 的打开密码，无密码时省略或传 None

    返回值：
        list[Document]: 每页对应一个 Document，page_content 为版面分析后的结构化文本
    """
    import fitz  # PyMuPDF
    import numpy as np

    engine = _get_paddle_structure()

    pdf_doc = _open_pdf_with_password(filepath, passwd)
    documents: list[Document] = []

    try:
        for page_idx in range(len(pdf_doc)):
            page = pdf_doc[page_idx]
            pix = page.get_pixmap(dpi=200)

            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            if pix.n == 4:  # RGBA → RGB
                img = img[:, :, :3]
            elif pix.n == 1:  # 灰度 → 三通道
                img = np.stack([img[:, :, 0]] * 3, axis=-1)

            # PP-Structure 识别：返回版面区域列表
            # 每个元素含 type / bbox / res 三个字段
            result = engine(img)

            page_text = _structure_result_to_text(result)

            documents.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source": filepath,
                        "page": page_idx + 1,
                        "layout_ocr": True,  # 标记为版面分析 OCR 生成
                    },
                )
            )
    finally:
        pdf_doc.close()

    return documents
