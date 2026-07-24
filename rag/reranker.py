"""
API Rerank 客户端模块（API Rerank Client Module）

什么是 Rerank？
    经过 BM25 + 向量双路召回、RRF 融合后，我们得到了大约 30 条候选文档。
    但这些候选只是「粗排」——BM25 只看关键词、向量召回只看语义相似度，都无法精确判断
    「这份文档到底能不能回答用户的 query」。
    Rerank（重排）的思路是：把 query 和每条候选文档组成一对，送给专门的相关性模型
    （如 bge-reranker-v2-m3、qwen3-rerank），让模型精确预测 query 和 document 的「匹配程度」，
    输出一个 0~1 的相关性分数，最后按这个分数重新排序。

为什么要把 Rerank 做成「API 调用」而不是本地模型？
    1. 部署成本：Rerank 模型虽然比 LLM 小，但好的中文 Rerank 模型仍有几十亿参数，
       对初学者的个人电脑不友好。
    2. 质量：国内大模型厂商（如阿里云 DashScope、智谱 AI、百川等）通常提供
       云端 Rerank API，模型质量高、更新快。
    3. 插件化：通过 Adapter 模式，未来可以无缝切换到本地模型或其他厂商，
       业务代码（hybrid_retriever.py、rag_service.py）一行都不用改。

本模块职责边界（严格遵守计划书要求）：
    ✅ 读取配置、从环境变量取 API Key
    ✅ 把 query + candidates 发 HTTP 请求给 Rerank API
    ✅ 解析响应、把 rerank_score 写回每条 RetrievalCandidate
    ✅ 按 fail_open 策略处理失败（true→回退 RRF 顺序；false→抛错给健康检查）
    ❌ 不做任何上下文预算裁剪（那是 context_budget.py 的事）
    ❌ 不做阈值过滤（那是 score_guard.py 的事）
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from typing import Any, Optional
import httpx
from rag.types import RetrievalCandidate
from utils.config_handler import rag_conf
from utils.logger_handler import logger

# DashScope 官方原生 Rerank API（三层 text-rerank 结尾，实测可用）
# 对应 provider=dashscope，请求格式为 {model, input:{query, documents}, parameters:{top_n,...}}
DASHSCOPE_RERANK_ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"

# 兼容模式默认 endpoint（百炼/阿里云 MaaS 兼容 OpenAI 风格）
# 对应 provider=api，请求格式为 {model, query, documents, top_n, ...}
COMPATIBLE_RERANK_ENDPOINT = "https://ws-yhwshpcezu6wk5m3.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/rerank"

# 遗留常量名（保持向后兼容，指向兼容模式）
DEFAULT_RERANK_ENDPOINT = COMPATIBLE_RERANK_ENDPOINT
# ------------------------------------------------------------------
# 配置解析
# ------------------------------------------------------------------
def _resolve_rerank_config() -> dict:
    """
    从 rag_conf 和环境变量中安全地解析 Rerank 配置。

    返回的字段：
        - enabled           : 是否启用 Rerank（默认 True）
        - provider          : 供应商标识（默认 "api"，预留 dashscope/jina/cohere 扩展）
        - endpoint          : Rerank API 的完整 URL（从配置或环境变量解析）
        - api_key           : API 密钥（从环境变量读取）
        - model             : 模型名（如 bge-reranker-v2-m3）
        - top_k             : 重排后保留的前 N 条（默认 6）
        - min_score         : 相关性阈值（低于此分数的候选会被 ScoreGuard 过滤，
                              本模块只负责写入，不负责过滤；默认 0.35）
        - timeout_seconds   : HTTP 请求超时（秒，默认 20）
        - fail_open         : 失败时是否「兜底」——
                              True  =  API 挂了也返回 RRF 原顺序（不影响用户体验）
                              False =  API 挂了直接抛异常（让健康检查发现问题）
    """
    rerank_cfg = rag_conf.get("rerank", {}) or {}
    retrieval_cfg = rag_conf.get("retrieval", {}) or {}

    # ---------- enabled ----------
    enabled: bool = bool(rerank_cfg.get("enabled", True))

    # ---------- provider / endpoint ----------
    provider: str = str(rerank_cfg.get("provider", "api")).lower()

    # 根据 provider 选择不同的「默认 endpoint」：
    #   - provider=dashscope → 用 DashScope 官方原生 API 路径（三层 text-rerank）
    #   - provider=api / 其他  → 用兼容模式路径（OpenAI-compatible 风格）
    if provider == "dashscope":
        default_ep_for_provider = DASHSCOPE_RERANK_ENDPOINT
    else:
        default_ep_for_provider = COMPATIBLE_RERANK_ENDPOINT

    # 优先级：
    #   1. YAML 里 rerank.endpoint 显式填写非空 → 使用它（覆盖代码常量）
    #   2. 否则 → 使用上面按 provider 选好的默认 endpoint
    # 说明：YAML endpoint 为空 / 只有占位符（解析后仍然为空字符串）时，自动走常量
    #       （这样 YAML 即使漏填或写成 ${FOO} 但环境变量没设，也不会崩）
    endpoint_raw = rerank_cfg.get("endpoint") or ""
    endpoint_resolved = _resolve_env_placeholder(str(endpoint_raw)).strip()
    if endpoint_resolved:
        endpoint: str = endpoint_resolved
    else:
        endpoint = default_ep_for_provider

    # ---------- api_key ----------
    # 优先级：
    #   1. YAML 里 rerank.api_key_env 指定的环境变量（默认：DASHSCOPE_API_KEY，和 LLM 共用同一个）
    #      这样默认场景不用再额外设置 RERANK_API_KEY。
    #   2. 如果未来你想让 Rerank 用独立的子账号 Key，才需要在 YAML 里写：
    #          api_key_env: RERANK_API_KEY
    #      然后在环境变量里单独设置 RERANK_API_KEY 和 DASHSCOPE_API_KEY 两个不同的值。
    #
    # 注意：这里不再做"读不到 api_key_env 再兜底读 DASHSCOPE_API_KEY"的二次逻辑，
    #      因为现在默认 api_key_env 本身就是 DASHSCOPE_API_KEY，二次兜底除了产生
    #      "我明明配置了独立 Key 却偷偷共用 LLM Key"这种隐蔽的串号风险外没有价值。
    api_key_env_name: str = str(rerank_cfg.get("api_key_env", "DASHSCOPE_API_KEY"))
    api_key: str = str(os.environ.get(api_key_env_name, "") or "")

    # ---------- 模型 / top_k / min_score / timeout / fail_open ----------
    model: str = str(rerank_cfg.get("model", "gte-rerank-v2"))
    top_k: int = int(
        rerank_cfg.get("top_k")
        or retrieval_cfg.get("final_top_k")
        or 6
    )
    min_score: float = float(rerank_cfg.get("min_score", 0.30))
    timeout_seconds: int = int(rerank_cfg.get("timeout_seconds", 20))
    fail_open: bool = bool(rerank_cfg.get("fail_open", True))

    return {
        "enabled": enabled,
        "provider": provider,
        "endpoint": endpoint,
        "api_key": api_key,
        "model": model,
        "top_k": top_k,
        "min_score": min_score,
        "timeout_seconds": timeout_seconds,
        "fail_open": fail_open,
    }


def _resolve_env_placeholder(value: str) -> str:
    """
    把形如 ${RERANK_API_BASE_URL} 的占位符替换为真实环境变量值。

    为什么需要这个函数：
        YAML 配置里写 endpoint: ${RERANK_API_BASE_URL}/api/v1/rerank 更灵活，
        不同环境（开发/测试/生产）可以通过环境变量切换，不用改代码和 YAML。
    """
    if not value:
        return ""
    import re
    pattern = re.compile(r"\$\{([A-Z0-9_]+)\}")

    def _replace(match: re.Match) -> str:
        env_name = match.group(1)
        return os.environ.get(env_name, "")

    return pattern.sub(_replace, value)


# ------------------------------------------------------------------
# 异常类
# ------------------------------------------------------------------
class RerankError(RuntimeError):
    """Rerank 过程中发生的可恢复 / 不可恢复异常的统一基类。"""


class RerankConfigError(RerankError):
    """配置缺失（endpoint / api_key 未配置）导致的异常。"""


class RerankApiError(RerankError):
    """调用 Rerank API 过程中发生的异常（网络、HTTP 非 2xx、响应格式错误等）。"""


# ------------------------------------------------------------------
# Adapter 模式：Rerank 客户端抽象基类
# ------------------------------------------------------------------
class BaseRerankerClient(ABC):
    """
    Rerank 客户端抽象基类（Abstract Base Class）。

    定义了所有 Rerank 实现必须遵守的接口：
        rerank(query, candidates) -> list[RetrievalCandidate]

    为什么用 ABC（抽象基类）+ 多态：
        未来接入不同供应商（DashScope、Jina、Cohere、本地 HuggingFace 模型），
        只要新建一个子类实现 rerank() 就行，调用方（hybrid_retriever.py）的代码
        完全不用改——这就是「面向接口编程，而非面向实现编程」。
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
    ) -> list[RetrievalCandidate]:
        """
        对候选文档执行重排。

        实现类必须保证：
            1. 输入的 candidates 顺序不变（即按 RRF 融合分排序的顺序）。
            2. 对每条 candidate 赋值 rerank_score（失败时按 fail_open 策略处理）。
            3. 返回按 rerank_score 降序排列的候选列表（数量 ≤ 输入数量）。

        参数:
            query:      用户问题字符串
            candidates: RRF 融合后的候选列表（已按 fusion_score 降序）

        返回:
            list[RetrievalCandidate]: 按 rerank_score 降序排列的候选列表
        """
        raise NotImplementedError


# ------------------------------------------------------------------
# 通用 HTTP Rerank 客户端（适配阿里云 DashScope / 任意 OpenAI-compatible Rerank API）
# ------------------------------------------------------------------
class HttpRerankerClient(BaseRerankerClient):
    """
    通用 HTTP Rerank 客户端。

    当前实现按 DashScope Rerank API 的官方文档格式构造请求 / 解析响应，
    同时兼容常见的 OpenAI-compatible Rerank 接口（响应字段差不多）。

    DashScope Rerank 请求格式参考：
        POST {endpoint}
        Headers: Authorization: Bearer {api_key}
        Body:
            {
                "model": "gte-rerank-v2",
                "query": "上海迪士尼必玩项目",
                "documents": ["doc1", "doc2", ...],
                "top_n": 6,
                "return_documents": false
            }
    响应格式参考：
        {
            "results": [
                {"index": 2, "relevance_score": 0.92},
                {"index": 0, "relevance_score": 0.81},
                ...
            ]
        }
    """

    def __init__(self, config: Optional[dict] = None):
        """
        初始化 HTTP Rerank 客户端。

        参数:
            config: 可选的自定义配置字典；不传则从 rag_conf + 环境变量解析。
        """
        self.cfg: dict = dict(config) if config is not None else _resolve_rerank_config()

        # 提取常用字段，方便后续代码写短一点
        self.enabled: bool = bool(self.cfg.get("enabled", True))
        self.fail_open: bool = bool(self.cfg.get("fail_open", True))
        self.timeout_seconds: int = int(self.cfg.get("timeout_seconds", 20))
        self.top_k: int = int(self.cfg.get("top_k", 6))
        self.min_score: float = float(self.cfg.get("min_score", 0.35))

        # 如果没启用，就没必要再校验 endpoint/api_key 了
        if not self.enabled:
            logger.info("[Rerank] 配置中 rerank.enabled=false，Rerank 阶段将被跳过")
            return

        # 配置校验（启用时必须有 endpoint 和 api_key）
        self.endpoint: str = str(self.cfg.get("endpoint") or "").strip()
        self.api_key: str = str(self.cfg.get("api_key") or "").strip()
        self.model: str = str(self.cfg.get("model", "bge-reranker-v2-m3"))
        self.provider: str = str(self.cfg.get("provider", "api"))

        missing: list[str] = []
        if not self.endpoint:
            missing.append("endpoint")
        if not self.api_key:
            missing.append("api_key")

        if missing:
            if self.fail_open:
                logger.warning(
                    "[Rerank] 配置缺失："
                    + "、".join(missing)
                    + "，fail_open=true → Rerank 将被跳过，回退到 RRF 融合顺序。"
                )
                # 逻辑上视为不启用（但保留 fail_open=True 的语义）
                self.enabled = False
            else:
                raise RerankConfigError(
                    "[Rerank] 配置缺失：" + "、".join(missing)
                    + "，且 fail_open=false，请检查 config/rag.yml 或环境变量。"
                )

        # 准备 HTTP 客户端（keep-alive + 超时默认值）
        # 注意：不在这里提前建连接，第一次 rerank() 调用时再建
        # 说明：默认不启用 http2=True——HTTP/2 依赖 h2 第三方包（未写入 requirements），
        #       在干净环境下会触发 ImportError 让 fail_open 永远降级。对 Rerank API 来说，
        #       常规 HTTP/1.1 的多路复用 + 单次请求延迟已足够满足需求，未来如需高并发
        #       Rerank 批调用，可在安装 `pip install httpx[http2]` 后手动改回 True。
        self._client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(self.timeout_seconds, connect=10.0),
        }

    # ------------------------------------------------------------------
    # 内部工具：校验 candidates 是否为空
    # ------------------------------------------------------------------
    @staticmethod
    def _is_trivial(candidates: list[RetrievalCandidate]) -> bool:
        """候选数量 ≤ 1 时没必要跑 Rerank，直接返回原顺序即可。"""
        return len(candidates) <= 1

    # ------------------------------------------------------------------
    # 构造请求
    # ------------------------------------------------------------------
    def _build_request_body(
        self, query: str, candidates: list[RetrievalCandidate]
    ) -> dict[str, Any]:
        """
        根据供应商构造请求 Body。

        两种格式：
          1. provider=dashscope → DashScope 官方原生格式（实测 qwen3-rerank 可用）
                {
                    "model": "qwen3-rerank",
                    "input": {
                        "query": "上海迪士尼必玩项目",
                        "documents": ["doc1", "doc2", ...]    # 必须是纯字符串数组
                    },
                    "parameters": {
                        "top_n": 6,
                        "return_documents": false
                    }
                }
          2. provider=api / 其他 → 通用 OpenAI-compatible 格式
                {
                    "model": "xxx",
                    "query": "上海迪士尼必玩项目",
                    "documents": ["doc1", "doc2", ...],
                    "top_n": 6,
                    "return_documents": false
                }
        """
        documents: list[str] = [c.doc.page_content or "" for c in candidates]
        top_n = min(self.top_k, len(candidates))

        if self.provider == "dashscope":
            return {
                "model": self.model,
                "input": {
                    "query": query,
                    "documents": documents,
                },
                "parameters": {
                    "top_n": top_n,
                    "return_documents": False,
                },
            }

        # 通用格式（兼容模式 / 其他厂商）
        return {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "return_documents": False,
        }

    def _build_request_headers(self) -> dict[str, str]:
        """
        构造 HTTP 请求头。

        说明：
            - DashScope 官方要求 Authorization: Bearer <api-key>
            - 个别厂商可能用 Api-Key: <api-key>，未来可按 provider 分支调整
        """
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    # ------------------------------------------------------------------
    # 解析响应
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_response(
        response_json: dict[str, Any],
        candidates: list[RetrievalCandidate],
    ) -> list[tuple[int, float]]:
        """
        把 Rerank API 的响应解析成「(原候选索引, rerank_score)」的元组列表。

        返回的列表顺序 = 响应中 results 的顺序（通常已按 relevance_score 降序）。

        兼容的响应格式（按优先级尝试）：
            1. {"output": {"results": [...]}}              —— DashScope 原生 API（qwen3-rerank 实测）
            2. {"results": [...]}                            —— DashScope 兼容模式 / 其他厂商标准
            3. {"data":    [...]}                            —— 某些 OpenAI-compatible
            4. 兜底：results/data 中只有 index 和 score 字段的任意组合
        """
        results_container: Optional[list[dict]] = None

        # 优先级 1：DashScope 原生格式 output.results
        output = response_json.get("output")
        if isinstance(output, dict) and isinstance(output.get("results"), list):
            results_container = output["results"]
        # 优先级 2：顶层 results
        elif isinstance(response_json.get("results"), list):
            results_container = response_json["results"]
        # 优先级 3：顶层 data
        elif isinstance(response_json.get("data"), list):
            results_container = response_json["data"]

        if results_container is None:
            # 响应既没有 results 也没有 data → 视为格式错误
            raise RerankApiError(
                f"[Rerank] API 响应格式无法识别，缺少 output.results/results/data 字段。响应前 800 字={str(response_json)[:800]}"
            )

        parsed: list[tuple[int, float]] = []
        for item in results_container:
            if not isinstance(item, dict):
                continue
            # index: 必须是整数，且在合法范围内
            idx_raw = item.get("index")
            if idx_raw is None:
                continue
            try:
                idx = int(idx_raw)
            except (TypeError, ValueError):
                continue
            if idx < 0 or idx >= len(candidates):
                continue

            # score: 多个可能的字段名
            score_raw = (
                item.get("relevance_score")
                or item.get("score")
                or item.get("relevance")
            )
            try:
                score = float(score_raw) if score_raw is not None else 0.0
            except (TypeError, ValueError):
                score = 0.0

            parsed.append((idx, score))

        if not parsed:
            raise RerankApiError("[Rerank] API 返回了 0 条有效结果，视为异常。")

        return parsed

    # ------------------------------------------------------------------
    # 主流程：HTTP 调用
    # ------------------------------------------------------------------
    def _call_api(
        self, query: str, candidates: list[RetrievalCandidate]
    ) -> list[RetrievalCandidate]:
        """
        真正发起 HTTP 请求、拿响应、回填 rerank_score、排序。

        失败时（任何异常）：
            - fail_open=true  → 抛 RerankApiError 给外层 rerank() 捕获并兜底
            - fail_open=false → 原样抛出
        """
        body = self._build_request_body(query, candidates)
        headers = self._build_request_headers()

        t0 = time.perf_counter()
        try:
            # 根据 provider 决定是否对 URL 做「自动补后缀」处理：
            #   - dashscope 原生：路径已经是三层 .../text-rerank/text-rerank，直接用，不要改
            #   - 其他 provider（兼容模式）：确保 endpoint 以 /rerank 结尾
            request_url = self.endpoint.rstrip("/")
            if self.provider != "dashscope":
                if not request_url.endswith("/rerank"):
                    request_url = request_url + "/rerank"

            with httpx.Client(**self._client_kwargs) as client:
                resp = client.post(request_url, headers=headers, json=body)
                if resp.status_code != 200:
                    raise RerankApiError(
                        f"[Rerank] HTTP {resp.status_code} != 200，body={resp.text[:500]}"
                    )
                try:
                    resp_json = resp.json()
                except ValueError as exc:
                    raise RerankApiError(
                        f"[Rerank] 响应不是合法 JSON：{resp.text[:300]}"
                    ) from exc
        except httpx.HTTPError as exc:
            # 网络层错误（超时、DNS、连接失败、TLS 等）
            raise RerankApiError(f"[Rerank] HTTP 网络错误：{exc}") from exc

        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        # 解析响应 -> (idx, score) 列表
        parsed = self._parse_response(resp_json, candidates)

        # --------------------------------------------------------------
        # 回填 rerank_score
        #   - 出现在响应中的候选：按 API 返回的值赋值
        #   - 没出现在响应中的候选：rerank_score = -1.0（代表没被 API 选中，
        #     后续 ScoreGuard 阶段会被过滤掉）
        # --------------------------------------------------------------
        # 先全部初始化为 -1.0（兜底值）
        for c in candidates:
            c.rerank_score = -1.0

        for idx, score in parsed:
            candidates[idx].rerank_score = score

        # 按 rerank_score 降序排序（先取 API 返回的那些，最后是没被 API 选中的）
        reranked = sorted(
            candidates,
            key=lambda c: c.rerank_score if c.rerank_score is not None else -1.0,
            reverse=True,
        )

        logger.info(
            f"[Rerank] HTTP 调用完成：耗时 {elapsed_ms}ms，"
            f"API 返回 {len(parsed)}/{len(candidates)} 条，"
            f"最高分={parsed[0][1]:.4f}（若 parsed 非空）"
            if parsed
            else f"[Rerank] HTTP 调用完成：耗时 {elapsed_ms}ms，但 parsed 为空"
        )
        return reranked

    # ------------------------------------------------------------------
    # 对外接口：rerank()
    # ------------------------------------------------------------------
    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
    ) -> list[RetrievalCandidate]:
        """
        对候选执行 Rerank（带 fail_open 兜底）。

        完整逻辑：
            1. 没启用 / 候选 ≤ 1 → 直接返回原列表（不写 rerank_score，等于跳过该阶段）
            2. 否则发 HTTP 请求
            3. 如果 HTTP 成功：返回已按 rerank_score 排序的列表
            4. 如果 HTTP 失败：
                - fail_open=true  → 返回原列表（顺序不变，沿用 RRF 融合分排序）
                - fail_open=false → 抛出 RerankApiError，让健康检查发现问题
        """
        # 快速路径：不需要跑 Rerank
        if not self.enabled or self._is_trivial(candidates):
            logger.debug(
                f"[Rerank] 跳过：enabled={self.enabled}，候选数={len(candidates)}（≤1 视为无需重排）"
            )
            return list(candidates)

        try:
            return self._call_api(query, candidates)
        except RerankError as exc:
            # 可预期的异常（配置错误、HTTP 错误、响应格式错误）
            if self.fail_open:
                logger.warning(
                    f"[Rerank] 重排失败，fail_open=true → 回退到 RRF 顺序。原因：{exc}"
                )
                # 返回原列表的浅拷贝（顺序不变，继续沿用 fusion_score 做后续排序）
                return list(candidates)
            else:
                # fail_open=false → 抛出异常让上层感知
                logger.error(
                    f"[Rerank] 重排失败，fail_open=false → 抛出异常。原因：{exc}",
                    exc_info=True,
                )
                raise
        except Exception as exc:
            # 完全不可预期的异常（写进兜底分支，防止把用户请求直接崩掉）
            logger.error(
                f"[Rerank] 未预期异常：{exc}，"
                + ("fail_open=true → 回退 RRF 顺序" if self.fail_open else "fail_open=false → 抛出"),
                exc_info=True,
            )
            if self.fail_open:
                return list(candidates)
            raise RerankApiError(f"[Rerank] 未预期异常：{exc}") from exc
