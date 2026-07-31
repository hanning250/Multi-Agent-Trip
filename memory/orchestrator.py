"""记忆分层编排器 MemoryOrchestrator。

职责：
1. 汇总 L1/L2/L3 三层，组装成给 Agent Prompt 用的 WorkingMemory
2. 当会话新增一轮后，负责写入 L1；并在满足条件时异步生成 L2 摘要
3. 清理：会话删除 / 用户主动清除时，联动清理 L1 + L2

调用时机（由 API 层控制）：
- ChatStream 开始生成回复前  -> build_working_memory(...)
- ChatStream 一轮结束后     -> on_turn_finished(...)  （写入 L1 + 判定是否触发摘要）
- ChatSession 删除时       -> clear_session(...)
"""

from __future__ import annotations

import asyncio
import logging
from typing import Iterable

from sqlalchemy.orm import Session as DBSession

from memory.short_term_store import ShortTermStore
from memory.summary_store import SummaryStore
from memory.summary_generator import SummaryGenerator
from memory.types import SessionSummary, SessionTurn, WorkingMemory
# L3 层：直接使用 memory.service.MemoryService（因为它已经聚合了 retriever + store）
# 通过在构造函数中允许传入 store 实例做依赖注入，避免 import 循环
from typing import TYPE_CHECKING
if TYPE_CHECKING:  # pragma: no cover
    from memory.mysql_store import MySQLMemoryStore
    from memory.service import MemoryService

_logger = logging.getLogger(__name__)


_PROMPT_TEMPLATE = """
<!-- 工作记忆（分层记忆系统聚合结果）
以下内容来源于本项目 3 层记忆系统：L1 最近轮次 + L2 历史滚动摘要 + L3 用户长期偏好/画像。
你必须将其作为事实的重要上下文，回答和规划时优先参考这些信息，不要让用户重复说过的话。
如果与用户当前表述冲突，以用户最新说法为准（并在规划结束后调用记忆写接口更新）。
========== BEGIN 工作记忆 ==========
{L1_BLOCK}

{L2_BLOCK}

{L3_BLOCK}
========== END 工作记忆 ==========
-->
"""


class MemoryOrchestrator:
    """三层记忆系统的统一入口。所有对三层的操作都应通过它。"""

    def __init__(
        self,
        *,
        short_term: ShortTermStore | None = None,
        summary_store: SummaryStore | None = None,
        summary_gen: SummaryGenerator | None = None,
        long_term: object | None = None,
        memory_service: object | None = None,
    ) -> None:
        self.short_term = short_term or ShortTermStore()
        self.summary_store = summary_store or SummaryStore()
        self.summary_gen = summary_gen or SummaryGenerator()
        # 长期记忆允许 2 种来源：
        #   - long_term: MySQLMemoryStore 实例 (有 list_memories/search_memories/update_memory...)
        #   - memory_service: MemoryService 实例 (有 store + build_context/search_relevant_memories)
        # 优先级：显式传入 > memory_service.store > 懒加载 MySQLMemoryStore
        self._memory_service = memory_service
        self.long_term = long_term

    # ======================================================================
    # API 1：组装 WorkingMemory 给 Agent 喂入 prompt
    # ======================================================================
    def build_working_memory(
        self,
        db: DBSession,
        *,
        session_id: str,
        user_id: str,
        current_query: str | None = None,
        include_l3: bool = True,
    ) -> WorkingMemory:
        """同步构建三层聚合的工作记忆。

        - L1: 直接从 Redis 读最近窗口轮次
        - L2: 从 session_summaries 表读历史摘要
        - L3: 从 MemoryStore.search 语义召回（如果 current_query 有），否则按 user_id 取 top-k 全局
        """
        wm = WorkingMemory()
        # ---- L1 ----
        l1_turns = self.short_term.get_turns(session_id)
        wm.l1_turns = l1_turns
        wm.l1_count = len(l1_turns)
        # ---- L2 ----
        l2_rows: list[SessionSummary] = self.summary_store.list_by_session(
            db, session_id, desc=False,
        )
        wm.l2_summaries = l2_rows
        wm.l2_count = len(l2_rows)
        # ---- L3 ----
        wm.l3_memories = []
        wm.l3_count = 0
        if include_l3:
            l3_list = self._get_l3_records(user_id=user_id, query=current_query, limit=20)
            if l3_list is None:
                l3_list = []
            wm.l3_memories = list(l3_list)
            wm.l3_count = len(wm.l3_memories)

        wm.prompt_fragment = self._build_prompt_fragment(wm)
        return wm

    # ------------------------------------------------------------------
    # internal: 从 memory_service 或 long_term store 取 L3 记录
    # ------------------------------------------------------------------
    def _get_l3_records(
        self, *, user_id: str, query: str | None, limit: int,
    ) -> list[object] | None:
        # 优先走 MemoryService.search_relevant_memories
        if self._memory_service is None and self.long_term is None:
            try:
                from memory.service import MemoryService as _MS
                from memory.mysql_store import MySQLMemoryStore
                # 懒加载，首次需要时才构造（避免 import 循环 + 冷启动慢）
                # 注意：MySQLMemoryStore 在 import 时不访问数据库，实例化也不访问，
                # 只有真正调方法才会建连接
                self.long_term = MySQLMemoryStore()
                self._memory_service = _MS(store=self.long_term)
            except Exception as e:
                _logger.warning("[Orchestrator] L3 懒加载失败: %s", e)
                return None

        ms = self._memory_service
        try:
            if ms is not None and query:
                if hasattr(ms, "search_relevant_memories"):
                    return list(ms.search_relevant_memories(user_id, query) or [])
                # 兼容：memory_service 没暴露这个方法就退回 list_user_memories
            if ms is not None and hasattr(ms, "list_user_memories"):
                return list(ms.list_user_memories(user_id, limit=limit) or [])
        except Exception as e:
            _logger.warning("[Orchestrator] L3 memory_service 调用失败: %s", e)

        # 最后兜底：long_term（MySQLMemoryStore）直接调用
        store = self.long_term
        if store is not None:
            try:
                if query and hasattr(store, "search_relevant_memories"):
                    return list(store.search_relevant_memories(user_id, query) or [])
                if hasattr(store, "list_memories"):
                    return list(store.list_memories(user_id, limit=limit, active_only=True) or [])
            except Exception as e:
                _logger.warning("[Orchestrator] L3 store 调用失败: %s", e)
        return None

    # ======================================================================
    # API 2：对话结束时写入 L1 + 异步触发 L2 摘要生成
    # ======================================================================
    def on_turn_finished(
        self,
        db: DBSession,
        *,
        session_id: str,
        user_id: str,
        user_message: str,
        assistant_message: str,
        tool_calls: object | None = None,
        user_msg_id: str | None = None,
        assistant_msg_id: str | None = None,
    ) -> tuple[SessionTurn, bool]:
        """一轮对话结束后写入 L1；如果满足摘要阈值，**同步** 触发一次摘要生成。

        返回 (session_turn, summary_triggered_flag)。
        真实生产环境可改为 BackgroundTasks 异步执行，此处同步实现便于测试与调试。
        """
        turn = self.short_term.append_turn(
            session_id,
            user_message=user_message,
            assistant_message=assistant_message,
            tool_calls=tool_calls,
            user_msg_id=user_msg_id,
            assistant_msg_id=assistant_msg_id,
        )

        # 计算 "未被覆盖的轮次"：L1 已有轮次  -  L2 中已被任何摘要覆盖过的 turns
        uncovered_turns = self._estimate_uncovered_turns(db, session_id)
        triggered = False
        if self.summary_gen.should_generate(uncovered_turns):
            _logger.info(
                "[Orchestrator] session=%s 未覆盖轮次=%s，触发摘要生成",
                session_id, uncovered_turns,
            )
            # 同步生成（真实生产建议放 asyncio.create_task 或 BackgroundTasks）
            result = self._do_generate_and_save_summary_sync(
                db, session_id=session_id, user_id=user_id,
            )
            triggered = bool(result)
        return turn, triggered

    # ======================================================================
    # API 3：清除整个会话的所有分层记忆（删除会话时调用）
    # ======================================================================
    def clear_session(self, db: DBSession, *, session_id: str) -> tuple[int, int]:
        """返回 (deleted_l2_summaries, always-0 l3 计数)。"""
        deleted_l2 = self.summary_store.delete_all_for_session(db, session_id)
        self.short_term.clear_session(session_id)
        return deleted_l2, 0

    # ======================================================================
    # Helpers
    # ======================================================================
    @staticmethod
    def _build_prompt_fragment(wm: WorkingMemory) -> str:
        l1_lines: list[str] = []
        if wm.l1_turns:
            l1_lines.append("### 🔁 L1 最近会话窗口（最近 " + str(wm.l1_count) + " 轮）")
            for t in wm.l1_turns:
                l1_lines.append(f"- [{t.turn_index}] 用户: {t.user_message}")
                l1_lines.append(f"- [{t.turn_index}] 助手: {t.assistant_message}")

        l2_lines: list[str] = []
        if wm.l2_summaries:
            l2_lines.append("### 📜 L2 会话历史摘要（滚动摘要，共 " + str(wm.l2_count) + " 条）")
            for idx, s in enumerate(wm.l2_summaries, 1):
                l2_lines.append(f"【摘要 {idx}/{wm.l2_count}】{s.summary_text}")

        l3_lines: list[str] = []
        if wm.l3_memories:
            l3_lines.append("### 🧠 L3 用户长期画像/偏好记忆（语义召回，共 " + str(wm.l3_count) + " 条）")
            for m in wm.l3_memories:
                scope_tag = f"[{m.scope}]" if m.scope else ""
                type_tag = f"[{m.type}]" if m.type else ""
                l3_lines.append(f"- {scope_tag}{type_tag} 置信度 {round(m.confidence, 2)} → {m.content}")

        return _PROMPT_TEMPLATE.format(
            L1_BLOCK="\n".join(l1_lines) if l1_lines else "### 🔁 L1：空（新会话）",
            L2_BLOCK="\n".join(l2_lines) if l2_lines else "### 📜 L2：空（尚未产生历史摘要）",
            L3_BLOCK="\n".join(l3_lines) if l3_lines else "### 🧠 L3：空（尚未提取长期偏好记忆）",
        )

    # 估算未被任何 L2 摘要覆盖的 L1 turns 数：
    #   简化算法 = L1 窗口总轮次  -  (已覆盖消息数 // 2)
    def estimate_uncovered_turns(self, db: DBSession, session_id: str) -> int:
        """Public wrapper for uncovered-turn estimation (preference / API reuse)."""
        return self._estimate_uncovered_turns(db, session_id)

    def _estimate_uncovered_turns(self, db: DBSession, session_id: str) -> int:
        total_turns = self.short_term.get_turn_count(session_id)
        covered_ids = self.summary_store.get_all_covered_msg_ids(db, session_id)
        # 保守估计：每 2 条 id = 1 轮（user + assistant）
        covered_turns_estimate = len(covered_ids) // 2
        return max(0, total_turns - covered_turns_estimate)

    def generate_and_save_summary_sync(
        self,
        db: DBSession,
        *,
        session_id: str,
        user_id: str,
    ) -> SessionSummary | None:
        """Public entry: SummaryGenerator + SummaryStore + L1 trim (same as on_turn_finished)."""
        return self._do_generate_and_save_summary_sync(
            db, session_id=session_id, user_id=user_id,
        )

    # 摘要生成 + 入库 + L1 trim（同步）
    def _do_generate_and_save_summary_sync(
        self,
        db: DBSession,
        *,
        session_id: str,
        user_id: str,
    ) -> SessionSummary | None:
        # 1) 已覆盖的消息 ID，用它过滤 L1 turns（挑出"最新未覆盖 N 轮"）
        covered_ids = self.summary_store.get_all_covered_msg_ids(db, session_id)
        all_turns = self.short_term.get_turns(session_id)

        # 粗略估计：covered_turns = covered_ids // 2，取前 N = all_turns - latest 保留轮
        # 为了保证摘要质量，我们至少抓 summary_gen.trigger_turns 条；如果总 turn 不足就取全部
        trigger_n = self.summary_gen.trigger_turns
        # 覆盖轮次下界：covered_ids // 2
        covered_turns = len(covered_ids) // 2
        turns_for_summary = all_turns[covered_turns:] if covered_turns < len(all_turns) else all_turns
        if not turns_for_summary:
            turns_for_summary = all_turns
        if len(turns_for_summary) > trigger_n * 2:
            turns_for_summary = turns_for_summary[: trigger_n * 2]

        # 2) 历史摘要文本（用于滚动合并）
        existing = self.summary_store.list_by_session(db, session_id, desc=False)
        existing_texts = [s.summary_text for s in existing]

        # 3) 调用 LLM（sync fallback）
        result = self.summary_gen.generate_summary_sync(
            turns=turns_for_summary,
            existing_summaries=existing_texts,
        )
        if result is None:
            return None
        summary_text, model_name = result

        # 4) 从 turns_for_summary 中估算被覆盖的 msg_ids（去重后与已覆盖的合并）
        latest_msg_ids = self.short_term.get_covered_msg_ids(session_id)
        # 过滤掉已覆盖过的，只保留这次新增的
        new_msg_ids = [mid for mid in latest_msg_ids if mid not in covered_ids]
        covered_msg_ids = new_msg_ids
        covered_msg_count = len(covered_msg_ids)

        # 5) 入库
        summary_rec = self.summary_store.create_summary(
            db,
            session_id=session_id,
            user_id=user_id,
            summary_text=summary_text,
            covered_msg_ids=covered_msg_ids,
            covered_msg_count=covered_msg_count,
            model_name=model_name,
        )
        # 6) 裁掉 L1 尾部"被覆盖且不再必要"的轮次：
        #    留 max(5, trigger_n//2) 轮在 L1 中，确保短期对话依然有原始消息。
        keep_turns = max(5, trigger_n // 2)
        current = self.short_term.get_turn_count(session_id)
        if current > keep_turns:
            remove_n = current - keep_turns
            _logger.info("[Orchestrator] 摘要完成，L1 尾部裁剪 %d 轮，保留 %d 轮", remove_n, keep_turns)
            self.short_term.trim_tail(session_id, remove_n)
        return summary_rec

    # ---- async wrapper（FastAPI BackgroundTasks 下使用）----------------
    async def generate_summary_background(
        self,
        db: DBSession,
        *,
        session_id: str,
        user_id: str,
    ) -> SessionSummary | None:
        loop = asyncio.get_running_loop()
        # 同步函数放线程池跑，避免阻塞事件循环
        return await loop.run_in_executor(
            None,
            lambda: self._do_generate_and_save_summary_sync(
                db, session_id=session_id, user_id=user_id,
            ),
        )


# 单例懒加载（只 import 时构造，不自动连 DB）
_orchestrator_singleton: MemoryOrchestrator | None = None


def get_memory_orchestrator() -> MemoryOrchestrator:
    """全局获取 MemoryOrchestrator 实例。"""
    global _orchestrator_singleton
    if _orchestrator_singleton is None:
        _orchestrator_singleton = MemoryOrchestrator()
    return _orchestrator_singleton
