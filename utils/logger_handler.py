"""
日志处理工具模块
================

本模块封装了 Python 标准库 logging 的常用配置，为整个项目提供统一的日志记录方案。

主要功能：
    - 自动创建 logs 日志存放目录
    - 定义统一的日志格式（包含时间、日志名、级别、文件名、行号、消息内容）
    - get_logger 函数：按名称创建 Logger，同时输出到控制台和文件
        * 控制台输出：INFO 及以上级别（方便运行时查看关键信息）
        * 文件输出  ：DEBUG 及以上级别（便于排错时追溯所有细节）
    - 自动去重：避免同一个 Logger 被重复添加 Handler 导致日志重复打印
    - 模块级 logger 单例：其他模块可直接 `from utils.logger_handler import logger` 使用

日志级别说明（从低到高）：
    DEBUG < INFO < WARNING < ERROR < CRITICAL
    例如设置 INFO 级别，意味着会显示 INFO、WARNING、ERROR、CRITICAL，
    但 DEBUG 级别的消息会被过滤掉。
"""

# 导入 Python 标准库的日志模块
import logging
# 导入路径工具函数，用于拼接相对于项目根目录的绝对路径
from utils.path_tool import get_abs_path

# os 模块：用于创建目录、拼接路径等操作系统相关功能
import os
# datetime 模块：用于在日志文件名中加入当前日期，实现按天分割日志
from datetime import datetime


# ========== 全局常量配置 ==========

# 日志文件保存的根目录（项目根目录下的 logs 文件夹）
# 使用绝对路径确保无论程序在哪个工作目录下运行，日志都能写到正确的位置
LOG_ROOT = get_abs_path("logs")

# 确保日志目录存在
# exist_ok=True 表示：如果目录已经存在，不抛出异常（而不是报错）
# 这是幂等操作：执行多次结果都一样
os.makedirs(LOG_ROOT, exist_ok=True)

# 统一的日志格式定义
# 使用 logging.Formatter 将日志记录格式化为指定的字符串
# 各字段含义：
#   %(asctime)s        : 日志打印时间（例如 2025-07-24 15:30:00,123）
#   %(name)s           : Logger 的名称（由 get_logger 的 name 参数指定）
#   %(levelname)s      : 日志级别名称（DEBUG / INFO / WARNING / ERROR / CRITICAL）
#   %(filename)s       : 打印这条日志所在的文件名（例如 main.py）
#   %(lineno)d         : 打印这条日志所在的代码行号（便于快速定位）
#   %(message)s        : 用户传入的日志消息内容
DEFAULT_LOG_FORMAT = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
)


def get_logger(
        name: str = "agent",
        console_level: int = logging.INFO,
        file_level: int = logging.DEBUG,
        log_file=None,
) -> logging.Logger:
    """
    按名称创建（或获取）一个 Logger 实例，并配置控制台输出和文件输出两个 Handler。

    什么是 Handler？
        Handler 决定日志最终输出到哪里：
            - StreamHandler：输出到控制台（命令行窗口）
            - FileHandler  ：输出到磁盘文件
        同一个 Logger 可以挂多个 Handler，实现一份日志同时打印在多个地方。

    为什么要避免重复添加 Handler？
        如果多次调用 get_logger("agent")，而每次都添加新的 Handler，
        那么一条日志会被打印多遍（挂了几个 Handler 就打印几遍）。
        因此在添加 Handler 前，先检查 logger.handlers 是否为空。

    参数说明：
        name (str)         : Logger 的名称，默认为 "agent"。
                             同名的 Logger 在 Python logging 体系中是单例的，
                             即 logging.getLogger("agent") 多次调用返回的是同一个对象。
        console_level (int): 控制台输出的最低日志级别，默认 INFO（过滤掉 DEBUG）。
                             这样控制台看起来不会被太多调试信息刷屏。
        file_level (int)   : 文件输出的最低日志级别，默认 DEBUG（保留最完整的日志）。
                             DEBUG 级别的信息只写到文件，方便后续出问题时排查。
        log_file (str)     : 自定义日志文件的完整路径。
                             传 None（默认）时会自动生成：LOG_ROOT/{name}_{日期}.log
                             例如：logs/agent_20250724.log

    返回值：
        logging.Logger: 配置好的 Logger 实例，可直接调用 .info()/.error() 等方法
    """
    # ==================== 第一步：获取 Logger 实例 ====================
    # logging.getLogger(name) 的特性：
    #   - 如果 name 对应的 Logger 不存在，就创建一个新的并返回
    #   - 如果已存在同名 Logger，直接返回已有的那个（单例模式）
    logger = logging.getLogger(name)

    # 设置 Logger 的全局最低级别
    # Logger 本身也有级别过滤：只有 >= 这个级别的消息，才会继续分发给各个 Handler
    # 这里设置为 DEBUG，确保所有级别都能到达 Handler，由 Handler 自己再做二次过滤
    logger.setLevel(logging.DEBUG)

    # ==================== 第二步：Handler 去重检查 ====================
    # logger.handlers 是一个列表，存放已挂载的所有 Handler
    # 如果列表不为空，说明这个 Logger 之前已经被配置过，直接返回即可
    # （否则会重复添加 Handler，导致同一条日志被打印多遍）
    if logger.handlers:
        return logger

    # ==================== 第三步：创建并添加控制台 Handler ====================
    # StreamHandler 默认会把日志输出到 sys.stderr（即控制台）
    console_handler = logging.StreamHandler()
    # 设置控制台输出的最低级别（默认 INFO）
    console_handler.setLevel(console_level)
    # 为控制台 Handler 绑定统一的日志格式
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)

    # 将控制台 Handler 挂载到 Logger 上
    logger.addHandler(console_handler)

    # ==================== 第四步：创建并添加文件 Handler ====================
    # 如果调用时没有指定自定义日志文件路径，则按"名称+日期"自动生成
    if not log_file:
        # 文件名示例：agent_20250724.log
        # %Y%m%d 表示 4 位年份 + 2 位月份 + 2 位日期
        log_file = os.path.join(LOG_ROOT, f"{name}_{datetime.now().strftime('%Y%m%d')}.log")

    # FileHandler 会把日志写入指定的磁盘文件
    # encoding='utf-8' 确保中文日志写入时不会乱码（默认可能是系统编码，中文 Windows 下常为 GBK）
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    # 设置文件输出的最低级别（默认 DEBUG，保留最完整的信息）
    file_handler.setLevel(file_level)
    # 为文件 Handler 绑定同样的统一日志格式
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)

    # 将文件 Handler 也挂载到 Logger 上
    logger.addHandler(file_handler)

    # ==================== 第五步：返回配置完成的 Logger ====================
    return logger


# ========== 模块级快捷单例（最常用的使用方式） ==========
# 其他模块只需执行：
#     from utils.logger_handler import logger
# 即可直接使用，无需再调用 get_logger()
# 这里使用默认配置：name="agent"，控制台 INFO 级别，文件 DEBUG 级别
logger = get_logger()


# 当直接运行本文件时，输出各种级别的日志示例，验证日志配置是否正常工作
# 运行方式：在项目根目录下执行 `python -m utils.logger_handler`
if __name__ == '__main__':
    # INFO 级别：常规运行信息，控制台和文件中都会出现
    logger.info("信息日志")
    # ERROR 级别：错误信息，控制台和文件中都会出现
    logger.error("错误日志")
    # WARNING 级别：警告信息，控制台和文件中都会出现
    logger.warning("警告日志")
    # DEBUG 级别：调试信息，只在文件中出现（因为控制台级别设为 INFO，过滤掉了 DEBUG）
    logger.debug("调试日志")
