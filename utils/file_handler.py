"""
文件处理工具模块
================

本模块封装了项目中常用的文件处理相关工具函数，主要包括：
    - get_file_sha256_hex     : 分块读取文件并计算 SHA-256 哈希值（用于知识库文件去重和文档注册）
    - listdir_with_allowed_type: 列出指定目录下特定后缀类型的所有文件
    - pdf_loader               : 使用 LangChain 的 PyPDFLoader 加载 PDF 文件为 Document 列表
    - txt_loader               : 使用 LangChain 的 TextLoader 加载 TXT 文本文件为 Document 列表

应用场景：
    在构建 RAG 知识库时，需要：
    1. 扫描目录下所有的 PDF/TXT 文档（使用 listdir_with_allowed_type）
    2. 计算文件 SHA-256 判断文件内容是否变化、避免重复添加（使用 get_file_sha256_hex）
    3. 将文档内容加载为 LangChain 可处理的 Document 对象（使用 pdf_loader / txt_loader）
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
# PyPDFLoader 用于读取 PDF 文件，TextLoader 用于读取纯文本文件
from langchain_community.document_loaders import PyPDFLoader, TextLoader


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


def pdf_loader(filepath: str, passwd=None) -> list[Document]:
    """
    使用 LangChain 的 PyPDFLoader 加载 PDF 文件，返回 Document 列表。

    说明：
        - 通常 PDF 的每一页会被转为一个独立的 Document 对象
        - 每个 Document 的 page_content 字段存放该页的文字内容
        - metadata 字段存放页码、来源文件路径等元信息

    参数说明：
        filepath (str): PDF 文件的完整路径
        passwd (str)  : 加密 PDF 的打开密码，无密码时省略或传 None

    返回值：
        list[Document]: LangChain Document 对象组成的列表，长度通常等于 PDF 的页数
    """
    # 1. 先用 PDF 文件路径（和密码）创建 PyPDFLoader 实例
    # 2. 再调用 .load() 方法执行实际的读取和解析操作，返回 Document 列表
    return PyPDFLoader(filepath, passwd).load()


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
