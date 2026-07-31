"""Unit tests for preference expert threshold helper (no live LLM)."""

import pytest


def test_should_compress_context_short_text():
    from agent.experts.preference import should_compress_context

    assert should_compress_context("hello world", threshold=100) is False
    assert should_compress_context("", threshold=100) is False


def test_should_compress_context_long_text():
    from agent.experts.preference import should_compress_context

    assert should_compress_context("x" * 101, threshold=100) is True
    assert should_compress_context("a" * 12001, threshold=12000) is True


def test_should_compress_context_exact_threshold_not_compressed():
    from agent.experts.preference import should_compress_context

    assert should_compress_context("x" * 100, threshold=100) is False


def test_get_compress_char_threshold_default(monkeypatch):
    from agent.experts import preference as pref_mod

    monkeypatch.setattr(pref_mod, "memory_conf", {})
    assert pref_mod.get_compress_char_threshold() == 12000


def test_get_compress_char_threshold_from_config(monkeypatch):
    from agent.experts import preference as pref_mod

    monkeypatch.setattr(
        pref_mod,
        "memory_conf",
        {"context_compress_char_threshold": 8000},
    )
    assert pref_mod.get_compress_char_threshold() == 8000
