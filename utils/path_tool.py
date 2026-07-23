"""
绝对路径工具模块
================

本模块为整个工程提供统一的、基于项目根目录的绝对路径拼接功能。

为什么需要这个模块？
    在 Python 项目中，相对路径是相对于「当前工作目录」（Current Working Directory, CWD）的。
    而 CWD 会随你运行脚本的方式不同而发生变化：
        - 在项目根目录下运行 `python main.py` → CWD 是项目根目录
        - 在子目录中运行 `python ../main.py` → CWD 是子目录
        - IDE 中直接点击运行按钮 → CWD 取决于 IDE 的配置
    如果直接使用相对路径（如 `open("config/rag.yml")`），很容易出现「明明文件存在却报找不到」的情况。

本模块的解决方案：
    以「当前文件（path_tool.py）所在的位置」为锚点，反推出项目的根目录，
    再把用户传入的相对路径（相对于项目根目录）拼接成绝对路径。
    这样无论程序从哪里启动，路径解析结果都始终一致。

典型用法：
    from utils.path_tool import get_abs_path
    config_path = get_abs_path("config/rag.yml")
    # 结果示例（Windows）：C:\\project\\config\\rag.yml
    # 结果示例（Linux）  ：/home/user/project/config/rag.yml
"""

# os 模块：提供文件路径操作相关的函数
import os


def get_project_root() -> str:
    """
    获取项目根目录的绝对路径。

    工作原理（层层向上回溯）：
        1. 先通过 __file__ 拿到「当前这个 Python 源文件」的路径
        2. 取它所在的目录 → 即 utils 文件夹的路径
        3. 再向上取一层目录 → 就是整个项目的根目录

    目录结构示意（假设项目名为 LangGraph-Trip-ReactAgent）：
        LangGraph-Trip-ReactAgent/      ← 项目根目录（本函数返回的就是这个路径）
        ├── utils/
        │   └── path_tool.py            ← __file__ 指向这里
        ├── config/
        ├── conversation/
        └── main.py

    返回值：
        str: 项目根目录的绝对路径
    """
    # __file__ 是 Python 的内置变量，存放「当前源文件」的路径
    # 例如在 Windows 下可能是："C:\\project\\utils\\path_tool.py"
    # os.path.abspath() 确保拿到的是绝对路径（即使 __file__ 是相对形式也会被转换）
    current_file = os.path.abspath(__file__)

    # os.path.dirname(path) 返回路径中去掉最后一级后的部分
    # 即：把文件名去掉，得到文件所在的文件夹路径
    # 例如 "C:\\project\\utils\\path_tool.py" → "C:\\project\\utils"
    current_dir = os.path.dirname(current_file)

    # 再向上回溯一层：utils 文件夹的上一级就是项目根目录
    # 例如 "C:\\project\\utils" → "C:\\project"
    project_root = os.path.dirname(current_dir)

    return project_root


def get_abs_path(relative_path: str) -> str:
    """
    将「相对于项目根目录」的相对路径，拼接成绝对路径。

    路径拼接说明：
        使用 os.path.join() 来拼接路径，而不是直接用字符串相加。
        好处是 os.path.join 会自动：
            - 处理不同操作系统的路径分隔符差异
                * Windows 下自动用反斜杠 \
                * Linux/Mac 下自动用正斜杠 /
            - 处理多余的分隔符，避免出现 "//" 或 "\\\\" 这样的错误

    参数说明：
        relative_path (str): 相对于项目根目录的路径，例如 "config/rag.yml"、"logs/"
                             支持正斜杠写法（跨平台统一写法，推荐使用）

    返回值：
        str: 拼接完成的绝对路径

    使用示例：
        >>> get_abs_path("config/agent.yml")
        'C:\\Users\\xxx\\project\\config\\agent.yml'  （Windows 下）
        '/home/user/project/config/agent.yml'           （Linux 下）
    """
    # 先获取项目根目录的绝对路径
    project_root = get_project_root()

    # os.path.join(a, b) 会把两个路径智能地拼接起来
    # 例：os.path.join("C:\\project", "config/rag.yml")
    #   → "C:\\project\\config\\rag.yml"（Windows 自动转反斜杠）
    return os.path.join(project_root, relative_path)


# 当直接运行本文件时，打印一个示例路径，验证函数是否正常工作
# 运行方式：在项目根目录下执行 `python -m utils.path_tool`
if __name__ == '__main__':
    # 打印配置文件 agent.yml 的绝对路径
    # 如果你看到完整的绝对路径而不是报错，说明本模块工作正常
    print(get_abs_path("config/agent.yml"))
