"""Unit tests for the JSON extraction helper (no Ollama needed)."""
import pytest
from omnipilot.llm.json_utils import extract_json


def test_plain_object():
    assert extract_json('{"a": 1, "b": [1, 2]}') == {"a": 1, "b": [1, 2]}


def test_code_fence():
    text = 'PLAN:\n```json\n[{"description": "open url", "surface": "browser"}]\n```'
    got = extract_json(text)
    assert isinstance(got, list) and got[0]["surface"] == "browser"


def test_prose_wrapping():
    text = 'Here is the plan you asked for:\n[{"description": "save", "surface": "excel"}]\nLet me know!'
    got = extract_json(text)
    assert got == [{"description": "save", "surface": "excel"}]


def test_trailing_comma():
    assert extract_json('[{"description": "x", "surface": "file",}]') == [
        {"description": "x", "surface": "file"}
    ]


def test_top_level_wrapper():
    assert extract_json('{"steps": [{"description": "a"}]}') == {"steps": [{"description": "a"}]}


def test_garbage_returns_none():
    assert extract_json("no json here at all") is None
    assert extract_json("") is None
    assert extract_json(None) is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
