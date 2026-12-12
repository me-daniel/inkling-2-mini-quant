"""fresh-sets.py (amendment 36): packing at conversation boundaries, and a tool conversation renders in the template."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("fresh_sets", ROOT / "scripts" / "fresh-sets.py")
fs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fs)


def test_pack_cuts_only_between_conversations():
    convs = [(i, "x", n) for i, n in enumerate([40, 30, 30, 50, 10])]
    parts = fs.pack(convs, 100)
    assert [[c[0] for c in p] for p in parts] == [[0, 1, 2], [3, 4]]
    assert all(sum(c[2] for c in p) <= 100 for p in parts)
    with pytest.raises(ValueError):
        fs.pack([(0, "x", 101)], 100)


def test_tool_roundtrip_renders():
    if not (ROOT / "models/Inkling-2-Mini/tokenizer.json").exists():
        pytest.skip("tokenizer missing")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Inkling-2-Mini"))
    tools = [{"type": "function", "function": {"name": "get_x", "description": "d",
              "parameters": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}}}]
    server_msg = {"content": "", "reasoning_content": "need x",
                  "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_x", "arguments": "{\"a\": \"1\"}"}}]}
    a = fs.assistant(server_msg)
    assert a["tool_calls"][0]["function"]["arguments"] == {"a": "1"}
    assert json.loads(fs.wire(a)["tool_calls"][0]["function"]["arguments"]) == {"a": "1"}
    msgs = [{"role": "user", "content": "get x for 1"}, a,
            {"role": "tool", "tool_call_id": "c0", "content": fs.tool_reply(a["tool_calls"][0], [{"name": "get_x", "content": {"v": 2}}])},
            {"role": "assistant", "content": "x is 2"}]
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, reasoning_effort="low")
    for s in ("tool_declare", "<|content_invoke_tool_json|>", "<|message_tool|>", "x is 2", "need x"):
        assert s in text, s
