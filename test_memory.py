import gc
import os
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from memory.extractor import extract_memory_candidates, _split_sentences, _classify_sentence
from memory.policy import normalize_text, should_store_candidate, apply_retention_policy, compact_candidates
from memory.store import SQLiteMemoryStore
from memory.service import MemoryService
from memory.context_builder import format_memory_context
from memory.identity import resolve_conversation_identity
from memory.types import MemoryCandidate, MemoryRecord


def print_section(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def _safe_remove_db(db_path: str, store_ref=None, max_retries: int = 5):
    if store_ref is not None:
        del store_ref
    gc.collect()
    for attempt in range(max_retries):
        try:
            if os.path.exists(db_path):
                os.unlink(db_path)
            for suffix in ("-wal", "-shm"):
                f = db_path + suffix
                if os.path.exists(f):
                    os.unlink(f)
            return
        except PermissionError:
            if attempt < max_retries - 1:
                time.sleep(0.2)
            else:
                pass


def test_1_extractor():
    print_section("测试1: 记忆提取器 (Extractor)")

    test_cases = [
        ("我喜欢自然风光，不喜欢人多的地方", ["preference-dislike", "preference-like"]),
        ("我预算3000元，带小孩一起去", ["constraint-budget", "constraint-child"]),
        ("我平时喜欢自由行，一般住经济型酒店", ["profile"]),
        ("上次去过北京故宫，之前也去过上海外滩", ["trip_history"]),
        ("北京天气怎么样？", ["question-no-memory"]),
        ("好的，谢谢", ["noise"]),
        ("这次旅行我想要慢节奏，别太赶", ["constraint-pace", "temporary-marker"]),
    ]

    all_pass = True
    for idx, (user_msg, expected_tags) in enumerate(test_cases, 1):
        sentences = _split_sentences(user_msg)
        print(f"\n  用例 {idx}: \"{user_msg}\"")
        print(f"    分句结果: {sentences}")

        candidates = extract_memory_candidates(user_msg)
        if candidates:
            for c in candidates:
                print(f"    提取到: type={c.type}, scope={c.scope}, confidence={c.confidence:.2f}")
                print(f"      内容: {c.content}")
        else:
            print(f"    结果: 未提取到记忆 (expected: {expected_tags})")

        if "noise" in expected_tags or "question-no-memory" in expected_tags:
            if len(candidates) == 0:
                print(f"    ✓ 通过")
            else:
                print(f"    ✗ 失败: 不应提取到记忆")
                all_pass = False
        else:
            if len(candidates) > 0:
                print(f"    ✓ 通过 (提取到 {len(candidates)} 条)")
            else:
                print(f"    ✗ 失败: 应该提取到记忆")
                all_pass = False

    return all_pass


def test_2_policy():
    print_section("测试2: 记忆策略 (Policy)")

    all_pass = True

    print("\n  2.1 normalize_text 文本规范化")
    cases = [
        ("  你好   世界  ", "你好 世界", True),
        ("\t带\t空格\n的文本", "带 空格 的文本", True),
    ]
    for raw, expected, _ in cases:
        result = normalize_text(raw)
        status = "✓" if result == expected else "✗"
        if result != expected:
            all_pass = False
        print(f"    {status} \"{raw}\" -> \"{result}\" (期望: \"{expected}\")")

    print("\n  2.2 should_store_candidate 存储过滤")
    noise_candidate = MemoryCandidate(
        type="preference", scope="travel",
        content="谢谢", confidence=0.9
    )
    short_candidate = MemoryCandidate(
        type="preference", scope="travel",
        content="好", confidence=0.9
    )
    low_conf_candidate = MemoryCandidate(
        type="preference", scope="travel",
        content="用户喜欢测试内容", confidence=0.3
    )
    good_candidate = MemoryCandidate(
        type="preference", scope="travel",
        content="用户喜欢自然风光", confidence=0.9
    )

    tests = [
        ("噪声(谢谢)", noise_candidate, False),
        ("过短内容", short_candidate, False),
        ("低置信度", low_conf_candidate, False),
        ("正常记忆", good_candidate, True),
    ]
    for name, cand, expected in tests:
        result = should_store_candidate(cand)
        status = "✓" if result == expected else "✗"
        if result != expected:
            all_pass = False
        print(f"    {status} {name}: should_store={result} (期望: {expected})")

    print("\n  2.3 apply_retention_policy 保留策略 (trip_history应有过期时间)")
    history_candidate = MemoryCandidate(
        type="trip_history", scope="trip",
        content="用户去过北京", confidence=0.8
    )
    temp_candidate = MemoryCandidate(
        type="preference", scope="travel",
        content="用户这次想住五星酒店", confidence=0.9
    )
    perm_candidate = MemoryCandidate(
        type="profile", scope="global",
        content="用户是北京人", confidence=0.85
    )

    for name, cand in [("trip_history", history_candidate),
                       ("临时标记(这次)", temp_candidate),
                       ("永久类型(profile)", perm_candidate)]:
        result = apply_retention_policy(cand)
        has_expiry = result.expires_at is not None
        print(f"    {name}: expires_at={'已设置' if has_expiry else '未设置(永久)'} -> {result.expires_at}")

    print("\n  2.4 compact_candidates 去重和压缩")
    duplicates = [
        MemoryCandidate(type="preference", scope="travel",
                        content="用户喜欢山景", confidence=0.9),
        MemoryCandidate(type="preference", scope="travel",
                        content="用户喜欢山景", confidence=0.95),
        MemoryCandidate(type="dislike", scope="travel",
                        content="用户不喜欢拥挤", confidence=0.92),
    ]
    compacted = compact_candidates(duplicates)
    print(f"    输入 {len(duplicates)} 条 (含1条重复), 输出 {len(compacted)} 条")
    if len(compacted) == 2:
        print("    ✓ 通过")
    else:
        print("    ✗ 失败: 去重不正确")
        all_pass = False

    return all_pass


def test_3_store():
    print_section("测试3: 记忆存储 (SQLiteMemoryStore)")

    all_pass = True
    tmp_db = tempfile.mktemp(suffix=".sqlite3")
    print(f"\n  使用临时数据库: {tmp_db}")

    try:
        store = SQLiteMemoryStore(db_path=tmp_db)
        user_id = "test-user-001"

        print("\n  3.1 upsert_candidate - 插入新记忆")
        cand1 = MemoryCandidate(
            type="preference", scope="travel",
            content="用户喜欢自然风光", confidence=0.9
        )
        rec1 = store.upsert_candidate(user_id, cand1)
        print(f"    插入后 id={rec1.id[:8]}..., confidence={rec1.confidence}")
        assert rec1.confidence == 0.9, "首次插入confidence应匹配"
        print("    ✓ 插入成功")

        print("\n  3.2 upsert_candidate - 更新相同记忆 (confidence取最大值)")
        cand1_update = MemoryCandidate(
            type="preference", scope="travel",
            content="用户喜欢自然风光", confidence=0.95
        )
        rec1_updated = store.upsert_candidate(user_id, cand1_update)
        print(f"    更新后 confidence={rec1_updated.confidence} (期望 0.95)")
        if rec1_updated.confidence == 0.95 and rec1_updated.id == rec1.id:
            print("    ✓ 更新成功 (id相同, confidence取最大)")
        else:
            print("    ✗ 更新失败")
            all_pass = False

        print("\n  3.3 插入更多不同类型的记忆")
        more_candidates = [
            MemoryCandidate(type="dislike", scope="travel",
                            content="用户不喜欢人多的地方", confidence=0.92),
            MemoryCandidate(type="constraint", scope="travel",
                            content="用户预算3000元", confidence=0.88),
            MemoryCandidate(type="profile", scope="global",
                            content="用户是学生", confidence=0.83),
            MemoryCandidate(type="trip_history", scope="trip",
                            content="用户去过杭州西湖", confidence=0.78),
        ]
        for c in more_candidates:
            rec = store.upsert_candidate(user_id, c)
            print(f"    + type={c.type}: {c.content[:20]}...")

        print("\n  3.4 list_memories - 列出所有记忆")
        all_records = store.list_memories(user_id=user_id, active_only=True)
        print(f"    共找到 {len(all_records)} 条活跃记忆")
        for r in all_records:
            print(f"      [{r.type}] confidence={r.confidence:.2f} | {r.content}")
        if len(all_records) >= 4:
            print("    ✓ 列表查询成功")
        else:
            print("    ✗ 列表查询失败")
            all_pass = False

        print("\n  3.5 search_memories - 搜索相关记忆")
        search_query = "我想找个预算内有自然风光的地方，不喜欢人多"
        results = store.search_memories(user_id=user_id, query_text=search_query, limit=3)
        print(f"    查询: \"{search_query}\"")
        print(f"    找到 {len(results)} 条相关记忆:")
        for idx, r in enumerate(results, 1):
            print(f"      {idx}. [{r.type}] {r.content}")
        if len(results) > 0 and results[0].type in ("preference", "constraint", "dislike"):
            print("    ✓ 搜索排序结果合理")
        else:
            print("    ⚠ 搜索结果需要人工确认")

        print("\n  3.6 delete_memory - 删除单条记忆")
        to_delete = all_records[0].id
        deleted = store.delete_memory(to_delete)
        remaining = store.list_memories(user_id=user_id)
        print(f"    删除 id={to_delete[:8]}... -> 成功={deleted}, 剩余 {len(remaining)} 条")
        if deleted and len(remaining) == len(all_records) - 1:
            print("    ✓ 删除成功")
        else:
            print("    ✗ 删除失败")
            all_pass = False

        print("\n  3.7 clear_user_memories - 清空用户所有记忆")
        cleared_count = store.clear_user_memories(user_id)
        after_clear = store.list_memories(user_id=user_id)
        print(f"    清除了 {cleared_count} 条, 剩余 {len(after_clear)} 条")
        if cleared_count > 0 and len(after_clear) == 0:
            print("    ✓ 清空成功")
        else:
            print("    ✗ 清空失败")
            all_pass = False

    finally:
        _safe_remove_db(tmp_db, store_ref=store)

    return all_pass


def test_4_service():
    print_section("测试4: 记忆服务 (MemoryService - 集成测试)")

    all_pass = True
    tmp_db = tempfile.mktemp(suffix=".sqlite3")

    try:
        store = SQLiteMemoryStore(db_path=tmp_db)
        service = MemoryService(store=store)
        user_id = "test-user-002"

        print("\n  4.1 remember - 从对话提取并保存记忆")
        user_msg = "我喜欢自然风光，预算5000元以内，不喜欢人太多的景点，我是学生党"
        saved = service.remember(user_id, user_msg)
        print(f"    用户消息: \"{user_msg}\"")
        print(f"    提取并保存了 {len(saved)} 条记忆:")
        for r in saved:
            print(f"      [{r.type}/scope={r.scope}] {r.content}")
        if len(saved) >= 3:
            print("    ✓ 记忆提取保存成功")
        else:
            print("    ⚠ 提取数量可能不足")
            all_pass = False if len(saved) == 0 else True

        print("\n  4.2 build_context - 构建上下文 (搜索+格式化)")
        query = "推荐个适合学生的自然景区，预算不要太高"
        context = service.build_context(user_id, query, limit=3)
        print(f"    查询: \"{query}\"")
        if context:
            print("    生成的上下文:")
            for line in context.split("\n"):
                print(f"      {line}")
            print("    ✓ 上下文构建成功")
        else:
            print("    ⚠ 上下文为空（可能搜索未命中）")

        print("\n  4.3 remember - 后续对话累加记忆")
        user_msg2 = "上次去过三亚了，这次想去北方看看，带老人一起出行"
        saved2 = service.remember(user_id, user_msg2)
        print(f"    用户消息: \"{user_msg2}\"")
        print(f"    新增 {len(saved2)} 条记忆")
        all_memories = store.list_memories(user_id=user_id)
        print(f"    总记忆数: {len(all_memories)}")

    finally:
        _safe_remove_db(tmp_db, store_ref=store)

    return all_pass


def test_5_identity_and_context():
    print_section("测试5: 身份识别 & 上下文格式化")

    all_pass = True

    print("\n  5.1 resolve_conversation_identity")
    tests = [
        (None, None, "默认情况"),
        ("session-123", None, "只有session_id"),
        (None, "user-456", "只有user_id"),
        ("  ", "  ", "空字符串"),
    ]
    for sid, uid, desc in tests:
        identity = resolve_conversation_identity(session_id=sid, user_id=uid)
        print(f"    {desc}:")
        print(f"      user_id={identity.user_id}, session_id={identity.session_id[:12]}...")
        print(f"      thread_id={identity.thread_id[:24]}...")
        assert identity.thread_id == f"{identity.user_id}:{identity.session_id}"
    print("    ✓ 身份识别工作正常")

    print("\n  5.2 format_memory_context")
    records = [
        MemoryRecord(
            id="1", user_id="u", type="preference", scope="travel",
            content="用户喜欢自然风光", confidence=0.9,
            source="conversation", created_at="", updated_at=""
        ),
        MemoryRecord(
            id="2", user_id="u", type="constraint", scope="travel",
            content="用户带老人出行", confidence=0.88,
            source="conversation", created_at="", updated_at=""
        ),
    ]
    context = format_memory_context(records)
    print("    生成的上下文:")
    for line in context.split("\n"):
        print(f"      {line}")
    if "用户喜欢自然风光" in context and "带老人出行" in context:
        print("    ✓ 上下文格式化正确")
    else:
        print("    ✗ 上下文格式化错误")
        all_pass = False

    empty_context = format_memory_context([])
    if empty_context == "":
        print("    ✓ 空记忆返回空字符串")
    else:
        print("    ✗ 空记忆处理错误")
        all_pass = False

    return all_pass


def main():
    print("\n" + "#" * 60)
    print("#" + " " * 58 + "#")
    print("#" + "  LangGraph-Trip-ReactAgent 记忆机制测试".center(58) + "#")
    print("#" + " " * 58 + "#")
    print("#" * 60)

    results = {}
    results["Extractor 提取器"] = test_1_extractor()
    results["Policy 策略"] = test_2_policy()
    results["Store 存储"] = test_3_store()
    results["Service 集成服务"] = test_4_service()
    results["Identity&Context 身份&上下文"] = test_5_identity_and_context()

    print_section("测试结果汇总")
    all_passed = True
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        if not passed:
            all_passed = False
        print(f"  {name:30s} {status}")

    print("\n" + "=" * 60)
    if all_passed:
        print("  🎉 所有测试通过！记忆机制工作正常！")
    else:
        print("  ⚠  部分测试未通过，请检查上方详细输出")
    print("=" * 60 + "\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())
