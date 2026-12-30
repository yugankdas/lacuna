import json

import pytest
from agent_harness.tools import local_tools
from agent_harness.tools.local_tools import _workspace_path

def test_workspace_rejects_parent_traversal():
    with pytest.raises(ValueError):
        _workspace_path("../outside.txt")

def test_workspace_accepts_nested_path():
    assert _workspace_path("notes/today.txt").name == "today.txt"

def test_read_file_reports_missing_workspace_file(monkeypatch, tmp_path):
    monkeypatch.setattr(local_tools, "WORKSPACE", tmp_path)

    with pytest.raises(FileNotFoundError, match="missing.ics"):
        local_tools.read_file("missing.ics")


def test_list_files_includes_extension_and_size(monkeypatch, tmp_path):
    (tmp_path / "notes.TXT").write_text("hello", encoding="utf-8")
    (tmp_path / "folder").mkdir()
    monkeypatch.setattr(local_tools, "WORKSPACE", tmp_path)

    result = json.loads(local_tools.list_files())

    assert result == {
        "files": [{
            "name": "notes.TXT",
            "extension": ".txt",
            "size_bytes": 5,
        }]
    }
