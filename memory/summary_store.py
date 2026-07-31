"""L2 滚动摘要存储：session_summaries 表的 CRUD 封装。

只依赖 db.session + ORM，不包含任何 LLM 调用逻辑。
摘要生成逻辑见 summary_generator.py。
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Sequence

from sqlalchemy.orm import Session as DBSession

from db.models import SessionSummary as SummaryORM
from memory.types import SessionSummary

_logger = logging.getLogger(__name__)


class SummaryStore:
    """L2 摘要的 CRUD 层。所有方法必须在外部传入 DBSession，保证
    orchestrator 可以把它和 chat_messages 的事务绑在一起提交。
    """

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def create_summary(
        self,
        db: DBSession,
        *,
        session_id: str,
        user_id: str,
        summary_text: str,
        covered_msg_ids: list[str],
        covered_msg_count: int,
        model_name: str | None = None,
    ) -> SessionSummary:
        now = datetime.now(timezone.utc)
        rec = SummaryORM(
            id=uuid.uuid4().hex,
            session_id=session_id,
            user_id=user_id,
            summary_text=summary_text,
            covered_msg_count=float(covered_msg_count),
            covered_msg_ids=json.dumps(covered_msg_ids, ensure_ascii=False),
            model_name=model_name,
            created_at=now,
            updated_at=now,
        )
        db.add(rec)
        db.flush()
        return self._orm_to_dto(rec)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def list_by_session(
        self,
        db: DBSession,
        session_id: str,
        *,
        limit: int | None = None,
        desc: bool = True,
    ) -> list[SessionSummary]:
        q = db.query(SummaryORM).filter(SummaryORM.session_id == session_id)
        q = q.order_by(SummaryORM.created_at.desc() if desc else SummaryORM.created_at.asc())
        if limit:
            q = q.limit(limit)
        return [self._orm_to_dto(r) for r in q.all()]

    def get_all_covered_msg_ids(
        self,
        db: DBSession,
        session_id: str,
    ) -> set[str]:
        """获取该 session 所有摘要已覆盖的 chat_message.id，用于去重。"""
        rows = db.query(SummaryORM.covered_msg_ids).filter(
            SummaryORM.session_id == session_id,
        ).all()
        result: set[str] = set()
        for (raw,) in rows:
            try:
                result.update(json.loads(raw))
            except Exception:
                continue
        return result

    def get_last_summary_time(
        self,
        db: DBSession,
        session_id: str,
    ) -> datetime | None:
        last = (
            db.query(SummaryORM.created_at)
            .filter(SummaryORM.session_id == session_id)
            .order_by(SummaryORM.created_at.desc())
            .first()
        )
        return last[0] if last else None

    def count_for_session(self, db: DBSession, session_id: str) -> int:
        return int(db.query(SummaryORM).filter(SummaryORM.session_id == session_id).count())

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------
    def delete_all_for_session(self, db: DBSession, session_id: str) -> int:
        q = db.query(SummaryORM).filter(SummaryORM.session_id == session_id)
        return int(q.delete(synchronize_session=False))

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _orm_to_dto(rec: SummaryORM) -> SessionSummary:
        try:
            ids: list[str] = list(json.loads(rec.covered_msg_ids))
        except Exception:
            ids = []
        return SessionSummary(
            id=rec.id,
            session_id=rec.session_id,
            user_id=rec.user_id,
            summary_text=rec.summary_text,
            covered_msg_count=int(rec.covered_msg_count or 0),
            covered_msg_ids=ids,
            model_name=rec.model_name,
            created_at=rec.created_at.isoformat() if rec.created_at else None,
            updated_at=rec.updated_at.isoformat() if rec.updated_at else None,
        )

    @staticmethod
    def orm_list_to_dto(rows: Sequence[SummaryORM]) -> list[SessionSummary]:
        return [SummaryStore._orm_to_dto(r) for r in rows]
