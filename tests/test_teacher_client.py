# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Offline unit tests for the teacher VLM client."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from regrpo.data.teacher_client import (
    DEFAULT_TEACHER_MODEL,
    TeacherClient,
    TeacherConfigError,
    TeacherJSONError,
    extract_json_object,
    load_env_file,
)


def _install_fake_openai(monkeypatch, content: str = '{"ok": true}') -> dict:
    captured: dict = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured["request"] = kwargs
            message = types.SimpleNamespace(content=content)
            choice = types.SimpleNamespace(message=message)
            return types.SimpleNamespace(choices=[choice])

    class FakeOpenAI:
        def __init__(self, *, api_key: str, base_url: str | None = None) -> None:
            captured["api_key"] = api_key
            captured["base_url"] = base_url
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    fake_openai = types.SimpleNamespace(
        OpenAI=FakeOpenAI,
        RateLimitError=type("RateLimitError", (Exception,), {}),
        APITimeoutError=type("APITimeoutError", (Exception,), {}),
        APIConnectionError=type("APIConnectionError", (Exception,), {}),
    )
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    return captured


def test_load_env_file_strips_quotes_and_ignores_comments(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "# comment line",
                "",
                "OPENAI_API_KEY='sk-test-123'",
                'OPENAI_BASE_URL="https://api.example.test/v1"',
                "REGRPO_TEACHER_MODEL=gpt-4o-mini",
                "INVALID_LINE_WITHOUT_EQUALS",
            ]
        ),
        encoding="utf-8",
    )
    env = load_env_file(env_path)
    assert env == {
        "OPENAI_API_KEY": "sk-test-123",
        "OPENAI_BASE_URL": "https://api.example.test/v1",
        "REGRPO_TEACHER_MODEL": "gpt-4o-mini",
    }


def test_extract_json_raw_object() -> None:
    assert extract_json_object('{"a": 1, "b": "ok"}') == {"a": 1, "b": "ok"}


def test_extract_json_from_markdown_fence() -> None:
    content = '```json\n{"failed_action": "x", "reflection": {"evidence": "empty"}}\n```'
    assert extract_json_object(content)["reflection"]["evidence"] == "empty"


def test_extract_json_from_plain_fence() -> None:
    content = '```\n{"key": "value"}\n```'
    assert extract_json_object(content) == {"key": "value"}


def test_extract_json_with_trailing_prose() -> None:
    content = '{"a": {"b": 2}}\nThis trailing explanation should be ignored.'
    assert extract_json_object(content) == {"a": {"b": 2}}


def test_extract_first_balanced_brace_block_with_prose_and_escaped_quotes() -> None:
    content = (
        'Here is the output:\n'
        '{"a": "brace } and \\"quote\\" inside string", "b": {"c": 3}}\n'
        'Trailing object {"d": 4}'
    )
    assert extract_json_object(content) == {
        "a": 'brace } and "quote" inside string',
        "b": {"c": 3},
    }


def test_extract_json_rejects_non_object_and_invalid_payloads() -> None:
    with pytest.raises(TeacherJSONError):
        extract_json_object(json.dumps(["not", "an", "object"]))
    with pytest.raises(TeacherJSONError):
        extract_json_object("plain prose with no json at all")
    with pytest.raises(TeacherJSONError):
        extract_json_object("prefix {not valid json} suffix")


def test_teacher_client_loads_config_from_env_vars(monkeypatch) -> None:
    captured = _install_fake_openai(monkeypatch, content='{"status": "ok"}')
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.test/v1")
    monkeypatch.setenv("REGRPO_TEACHER_MODEL", "gpt-4o-custom")

    client = TeacherClient()
    result = client.complete_json("sys prompt", "user prompt")

    assert result == {"status": "ok"}
    assert captured["api_key"] == "sk-env-key"
    assert captured["base_url"] == "https://proxy.example.test/v1"
    assert captured["request"]["model"] == "gpt-4o-custom"


def test_teacher_client_defaults_model_and_base_url(monkeypatch) -> None:
    captured = _install_fake_openai(monkeypatch, content='{"ok": true}')
    monkeypatch.setenv("OPENAI_API_KEY", "sk-default-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("REGRPO_TEACHER_MODEL", raising=False)

    client = TeacherClient()
    _, model = client._get_client()

    assert model == DEFAULT_TEACHER_MODEL
    assert captured["api_key"] == "sk-default-key"
    assert captured["base_url"] is None


def test_teacher_client_precedence_args_over_env_file_over_os_env(
    monkeypatch, tmp_path: Path
) -> None:
    captured = _install_fake_openai(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-os-env")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://os-env.test/v1")
    monkeypatch.setenv("REGRPO_TEACHER_MODEL", "os-model")

    env_path = tmp_path / "teacher.env"
    env_path.write_text(
        "\n".join(
            [
                "OPENAI_API_KEY=sk-file-key",
                "OPENAI_BASE_URL=https://file.test/v1",
                "REGRPO_TEACHER_MODEL=file-model",
            ]
        ),
        encoding="utf-8",
    )

    from_file = TeacherClient(env_path=env_path)
    _, file_model = from_file._get_client()
    assert file_model == "file-model"
    assert captured["api_key"] == "sk-file-key"
    assert captured["base_url"] == "https://file.test/v1"

    from_args = TeacherClient(
        model="arg-model",
        api_key="sk-arg-key",
        base_url="https://arg.test/v1",
        env_path=env_path,
    )
    _, arg_model = from_args._get_client()
    assert arg_model == "arg-model"
    assert captured["api_key"] == "sk-arg-key"
    assert captured["base_url"] == "https://arg.test/v1"


def test_teacher_client_raises_on_missing_api_key(monkeypatch) -> None:
    _install_fake_openai(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("REGRPO_TEACHER_MODEL", raising=False)

    client = TeacherClient()
    with pytest.raises(TeacherConfigError, match="OPENAI_API_KEY"):
        client._get_client()
