"""Lifecycle 治理：未使用记忆置信度衰减、过期记忆清理、历史摘要归档。

计划调度（由外部 cron 或 uvicorn startup_event 异步任务启动）：
    python -m memory.lifecycle --job=retention            # 全量：衰减 + 过期清理 + 归档
    python -m memory.lifecycle --job=retention --dry-run  # 仅打印将做的改动，不实际执行

Phase 5 目前实现了：
1. run_retention_job() —— 记忆置信度衰减 + 过期清理
2. 框架占位：summary_archive_older_than_days()，预留后续 Phase 3/Phase 5 补充
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

from sqlalchemy import and_, or_
from sqlalchemy.orm import Session as DBSession

from db.base import session_scope
from db.models import Memory as MemoryORM
from utils.config_handler import memory_conf
from utils.logger_handler import logger

_LOG = logging.getLogger(__name__)


class RetentionStats(NamedTuple):
    decayed_count: int = 0
    decayed_to_paused: int = 0
    deleted_expired: int = 0
    deleted_low_conf: int = 0
    summaries_archived: int = 0


class MemoryLifecycleManager:
    """Phase 5: 记忆生命周期治理。"""

    def __init__(self) -> None:
        mc = memory_conf or {}
        lifecycle = (mc.get("lifecycle", {}) if isinstance(mc.get("lifecycle"), dict) else {})
        self._unused_days_decay_lo = int(lifecycle.get("unused_days_decay_lo", 7))
        self._unused_days_decay_hi = int(lifecycle.get("unused_days_decay_hi", 30))
        self._decay_amount_lo = float(lifecycle.get("decay_amount_lo", 0.05))
        self._decay_amount_hi = float(lifecycle.get("decay_amount_hi", 0.20))
        self._min_confidence = float(lifecycle.get("min_confidence", 0.15))
        self._pause_when_below = bool(lifecycle.get("pause_when_below_min_confidence", True))
        self._days_to_archive_summaries = int(lifecycle.get("summary_archive_days", 180))

    # ------------------------------------------------------------------
    # 主入口：完整的 retention 任务
    # ------------------------------------------------------------------
    def run_retention_job(self, db: DBSession, *, dry_run: bool = False) -> RetentionStats:
        stats = RetentionStats()
        now = datetime.now(timezone.utc)

        decayed, decayed_pause = self._decay_unused_memories(db, now, dry_run=dry_run)
        deleted_expired = self._delete_expired_memories(db, now, dry_run=dry_run)
        deleted_low = self._delete_or_pause_low_confidence(db, dry_run=dry_run)
        archived = self._archive_old_summaries(db, now, dry_run=dry_run)

        stats = RetentionStats(
            decayed_count=decayed,
            decayed_to_paused=decayed_pause,
            deleted_expired=deleted_expired,
            deleted_low_conf=deleted_low,
            summaries_archived=archived,
        )
        _LOG.info(
            "[Retention] 完成 retention 任务: decayed=%d (pause=%d), del_expired=%d, "
            "del_low_conf=%d, summaries_archived=%d  (dry_run=%s)",
            stats.decayed_count, stats.decayed_to_paused,
            stats.deleted_expired, stats.deleted_low_conf,
            stats.summaries_archived, dry_run,
        )
        return stats

    # ------------------------------------------------------------------
    # 子步骤
    # ------------------------------------------------------------------
    def _decay_unused_memories(
        self, db: DBSession, now: datetime, *, dry_run: bool,
    ) -> tuple[int, int]:
        """对长期 active 且"未使用超过 lo 天"的记忆做置信度线性衰减。

        使用未使用天数（now - last_used_at）在 [lo, hi] 之间线性映射，
        衰减量在 [decay_amount_lo, decay_amount_hi] 之间。
        """
        threshold_lo = now - timedelta(days=self._unused_days_decay_lo)
        threshold_hi = now - timedelta(days=self._unused_days_decay_hi)

        rows = db.query(MemoryORM).filter(
            MemoryORM.status == "active",
            MemoryORM.lifecycle.in_(["long_term", "single_trip"]),
            # last_used_at 比 lo 更早，或 last_used_at is NULL 且 created_at < lo
            or_(
                MemoryORM.last_used_at <= threshold_lo,
                and_(MemoryORM.last_used_at.is_(None), MemoryORM.created_at <= threshold_lo),
            ),
        ).all()

        decayed = 0
        decayed_pause = 0
        for m in rows:
            ref_time = m.last_used_at or m.created_at
            days_unused = max(0.0, (now - ref_time.replace(tzinfo=timezone.utc)).total_seconds() / 86400)
            # 线性插值衰减比例 0..1
            if days_unused <= self._unused_days_decay_lo:
                ratio = 0.0
            elif days_unused >= self._unused_days_decay_hi:
                ratio = 1.0
            else:
                ratio = (days_unused - self._unused_days_decay_lo) / max(
                    1e-6, (self._unused_days_decay_hi - self._unused_days_decay_lo)
                )
            amount = (
                self._decay_amount_lo
                + (self._decay_amount_hi - self._decay_amount_lo) * ratio
            )
            new_conf = max(0.0, min(1.0, float(m.confidence) - amount))
            if new_conf >= float(m.confidence):
                continue
            decayed += 1
            if not dry_run:
                m.confidence = new_conf
                m.updated_at = now
            if new_conf < self._min_confidence and self._pause_when_below:
                decayed_pause += 1
                if not dry_run:
                    m.status = "paused"
        if not dry_run and decayed:
            db.flush()
        return decayed, decayed_pause

    def _delete_expired_memories(self, db: DBSession, now: datetime, *, dry_run: bool) -> int:
        q = db.query(MemoryORM).filter(MemoryORM.expires_at.isnot(None), MemoryORM.expires_at <= now)
        n = int(q.count())
        if n and not dry_run:
            q.delete(synchronize_session=False)
        return n

    def _delete_or_pause_low_confidence(self, db: DBSession, *, dry_run: bool) -> int:
        """对 temporary 且 confidence < min_confidence 的直接删除；
        对 long_term 且 confidence < min_confidence 的前面步骤已经 pause，此处不再重复删。
        """
        q = db.query(MemoryORM).filter(
            MemoryORM.lifecycle == "temporary",
            MemoryORM.confidence < self._min_confidence,
        )
        n = int(q.count())
        if n and not dry_run:
            q.delete(synchronize_session=False)
        return n

    def _archive_old_summaries(self, db: DBSession, now: datetime, *, dry_run: bool) -> int:
        """Phase 5 占位：对 180 天前的老摘要做归档。

        当前实现：先 count，返回数量但不真正做移动（归档目标存储还没定义）。
        等 Phase 3 完成后可以改为："把老摘要移到 session_summaries_archive 表"。
        """
        from db.models import SessionSummary
        cutoff = now - timedelta(days=self._days_to_archive_summaries)
        n = db.query(SessionSummary).filter(SessionSummary.created_at <= cutoff).count()
        return int(n)


def run_lifecycle_from_cli(argv: list[str] | None = None) -> RetentionStats:
    parser = argparse.ArgumentParser(description="运行记忆生命周期治理任务")
    parser.add_argument(
        "--job", default="retention", choices=["retention"],
        help="要运行的治理任务名",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印将要做的变更，不写 DB")
    args = parser.parse_args(argv)

    mgr = MemoryLifecycleManager()
    with session_scope() as db:
        if args.job == "retention":
            stats = mgr.run_retention_job(db, dry_run=args.dry_run)
    logger.info(
        "[Lifecycle-CLI] job=%s dry_run=%s stats=%s",
        args.job, args.dry_run, stats,
    )
    print(
        f"[Lifecycle] job={args.job} dry_run={args.dry_run} → "
        f"decayed={stats.decayed_count} (pause={stats.decayed_to_paused}), "
        f"del_expired={stats.deleted_expired}, del_low_conf={stats.deleted_low_conf}, "
        f"summaries_archived={stats.summaries_archived}"
    )
    return stats


if __name__ == "__main__":
    run_lifecycle_from_cli()
