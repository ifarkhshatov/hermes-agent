"""Tests for per-model runtime overrides (``compression.model_overrides``).

Local models (e.g. a 131K Qwen4 served by MoEShift) need different compression runtime settings
than cloud models used in the same chat: background prepare-ahead is too slow for them, the aux
summariser needs a thinking budget / longer timeout. ``compression.model_overrides`` maps a model
key (same longest-substring / optional ``<provider>:`` scope grammar as ``model_thresholds``) to
``prepare_ahead`` / ``summary_timeout`` / ``summary_extra_body``. The compressor re-resolves the
override on ``update_model()`` (``/model`` switch), so cloud models keep their own settings.
"""

from types import SimpleNamespace
from unittest.mock import patch

from agent.context_compressor import ContextCompressor, resolve_model_override


class TestResolveModelOverride:
    def test_matching_and_scoping(self):
        overrides = {
            "qwen4local:qwen4-35b-a3b": {"prepare_ahead": False},
            "qwen4-35b": {"prepare_ahead": True},
        }
        assert resolve_model_override("qwen4-35b-a3b-rco-gsq-iq3-xxs", overrides, "qwen4local") == {
            "prepare_ahead": False
        }
        # Same slug on another provider: only the bare key matches.
        assert resolve_model_override("qwen4-35b-a3b-rco-gsq-iq3-xxs", overrides, "openrouter") == {
            "prepare_ahead": True
        }
        assert resolve_model_override("gpt-6-luna", overrides, "opencode-go") == {}
        assert resolve_model_override("qwen4-35b-a3b", None, "qwen4local") == {}
        # Non-dict values are ignored.
        assert resolve_model_override("gpt-6-luna", {"gpt-6": "nope"}, "opencode-go") == {}


class TestCompressorModelOverrides:
    @patch("agent.context_compressor.get_model_context_length", return_value=131_072)
    def test_override_applies_and_follows_a_model_switch(self, _mock):
        overrides = {
            "qwen4local:qwen4-35b-a3b": {
                "prepare_ahead": False,
                "summary_timeout": 900,
                "summary_extra_body": {"thinking_budget_tokens": 1024},
            }
        }
        cc = ContextCompressor(
            model="qwen4-35b-a3b-rco-gsq-iq3-xxs", provider="qwen4local",
            model_overrides=overrides, prepare_ahead=True, quiet_mode=True,
        )
        assert cc.prepare_ahead is False
        assert cc.prepared_compaction is None
        assert cc.summary_timeout == 900
        assert cc.summary_extra_body == {"thinking_budget_tokens": 1024}

        # Switch to a cloud model: the global settings apply again.
        cc.update_model(model="gpt-6-luna", context_length=200_000, provider="opencode-go")
        assert cc.prepare_ahead is True
        assert cc.prepared_compaction is not None
        assert cc.summary_timeout is None and cc.summary_extra_body is None

        # And back to the local model: the override applies again.
        cc.update_model(model="qwen4-35b-a3b-rco-gsq-iq3-xxs", context_length=131_072, provider="qwen4local")
        assert cc.prepare_ahead is False and cc.prepared_compaction is None

    @patch("agent.context_compressor.get_model_context_length", return_value=131_072)
    def test_no_override_keeps_the_global_values(self, _mock):
        cc = ContextCompressor(
            model="qwen4-35b-a3b-rco-gsq-iq3-xxs", provider="qwen4local",
            model_overrides={}, prepare_ahead=True, quiet_mode=True,
        )
        assert cc.prepare_ahead is True and cc.prepared_compaction is not None
        assert cc.summary_timeout is None and cc.summary_extra_body is None

    @patch("agent.context_compressor.get_model_context_length", return_value=131_072)
    def test_summary_call_carries_the_override_timeout_and_extra_body(self, _mock):
        from agent import context_compressor as cc_mod

        cc = ContextCompressor(
            model="qwen4-35b-a3b-rco-gsq-iq3-xxs", provider="qwen4local",
            model_overrides={"qwen4local:qwen4-35b": {
                "summary_timeout": 900, "summary_extra_body": {"thinking_budget_tokens": 1024},
            }},
            prepare_ahead=False, quiet_mode=True,
        )
        captured = {}

        def fake_call_llm(**kwargs):
            captured.update(kwargs)
            raise RuntimeError("boom")

        with patch.object(cc_mod, "call_llm", fake_call_llm):
            try:
                cc._call_summary_llm([{"role": "user", "content": "summarize"}], 0.0)
            except Exception:
                pass
        assert captured.get("timeout") == 900.0
        assert captured.get("extra_body") == {"thinking_budget_tokens": 1024}


def test_parse_compression_config_collects_model_overrides(tmp_path, monkeypatch):
    from agent.agent_init import _parse_compression_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = SimpleNamespace(model="qwen4-35b-a3b-rco-gsq-iq3-xxs", provider="qwen4local",
                            api_mode="chat_completions", quiet_mode=True)
    cfg = {"compression": {"model_overrides": {
        "qwen4local:qwen4-35b": {
            "prepare_ahead": False,
            "summary_timeout": 900,
            "summary_extra_body": {"thinking_budget_tokens": 1024},
        },
        "bad": "not-a-dict",
    }}}
    cs = _parse_compression_config(agent, cfg)
    assert cs.prepare_ahead is True  # global value stays; the compressor applies the override
    assert cs.model_overrides == {"qwen4local:qwen4-35b": {
        "prepare_ahead": False,
        "summary_timeout": 900,
        "summary_extra_body": {"thinking_budget_tokens": 1024},
    }}
