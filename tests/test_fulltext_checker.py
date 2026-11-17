import hashlib
import json
import runpy
import sqlite3
import sys
from pathlib import Path

import pytest


def manifest(tmp_path):
    body = b"# missing"
    (tmp_path / "body.md").write_bytes(body)
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"files": [{"source": "missing.pptx", "markdown": "body.md",
                                        "markdown_sha256": hashlib.sha256(body).hexdigest()}]}), encoding="utf-8")
    return p


def test_checker_does_not_migrate_input_database(tmp_path, monkeypatch):
    db = tmp_path / "old.sqlite3"
    connection = sqlite3.connect(db)
    connection.execute("CREATE TABLE original_marker(value TEXT)")
    connection.commit()
    connection.close()
    before = db.read_bytes()
    monkeypatch.setattr(sys, "argv", ["check_fulltext.py", str(manifest(tmp_path)), "--db", str(db)])
    with pytest.raises(AssertionError):  # Fixture intentionally has no cached document.
        runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_fulltext.py"), run_name="__main__")
    assert db.read_bytes() == before


def test_checker_does_not_create_missing_input_database(tmp_path, monkeypatch):
    db = tmp_path / "missing.sqlite3"
    monkeypatch.setattr(sys, "argv", ["check_fulltext.py", str(manifest(tmp_path)), "--db", str(db)])
    with pytest.raises(FileNotFoundError):
        runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_fulltext.py"), run_name="__main__")
    assert not db.exists()
