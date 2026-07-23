"""记忆检索器轻量封装模块。

本模块只包含一个类 :class:`MemoryRetriever`，它是对
:meth:`SQLiteMemoryStore.search_memories <memory.store.SQLiteMemoryStore.search_memories>`
的一层极薄封装。

存在这层封装的意义是：

1. **面向未来扩展**：如果以后想把底层从 SQLite 换成向量数据库（如 Chroma / Milvus）
   或者加一层语义向量检索，只需改 ``retrieve`` 的实现即可，上层调用方不用动；
2. **与 store 解耦**：上层（:class:`~memory.service.MemoryService`）面向检索器编程，
   而不是直接依赖 store，符合单一职责原则；
3. **留接口**：将来可以在这里加缓存层（LRU cache）、日志埋点、A/B 对比不同检索策略等。
"""

from __future__ import annotations

from memory.store import SQLiteMemoryStore
from memory.types import MemoryRecord


class MemoryRetriever:
    """记忆检索器：根据用户当前查询从记忆库中找出最相关的 N 条记录。

    当前实现非常薄——直接把参数转发给底层 ``SQLiteMemoryStore.search_memories`` 方法。
    但保留这一层作为扩展点。

    :param store: 持久化存储器实例，由构造 :class:`MemoryService` 时注入。
    """

    def __init__(self, store: SQLiteMemoryStore):
        # 保存存储器引用，后续 retrieve 时调用它的搜索方法
        self.store = store

    def retrieve(self, user_id: str, query: str, limit: int = 5) -> list[MemoryRecord]:
        """执行一次记忆检索。

        :param user_id: 当前用户 id，只在该用户的记忆中搜索。
        :param query: 用户当前的问题/输入，用来做相似度打分。
        :param limit: 最多返回多少条，默认 5。
        :return: 按综合得分从高到低排序的记忆列表。
        """
        # 转发给 store.search_memories；active_only 默认为 True，即自动跳过过期记忆
        return self.store.search_memories(user_id=user_id, query_text=query, limit=limit)
