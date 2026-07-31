"""提示词文件加载模块。"""

from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger


def load_prompt(name: str) -> str:
    """按角色名加载系统提示词。

    从 ``prompts_conf[f"{name}_prompt_path"]`` 读取相对路径并返回文件全文。
    例如 ``load_prompt("header")`` 读取 ``header_prompt_path``。
    """
    key = f"{name}_prompt_path"
    try:
        prompt_path = get_abs_path(prompts_conf[key])
    except KeyError as e:
        logger.error(
            "[load_prompt] 在 yaml 配置项中没有 %s 配置项",
            key,
        )
        raise e

    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error("[load_prompt] 解析提示词出错，name=%s，%s", name, str(e))
        raise e
