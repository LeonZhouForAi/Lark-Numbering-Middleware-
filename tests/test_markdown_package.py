import hashlib
import json
import runpy
import sys
from pathlib import Path


def test_package_ignores_previous_content_hash_cache(tmp_path, monkeypatch):
    source, cache, output = tmp_path / "source", tmp_path / "cache", tmp_path / "output"
    source.mkdir()
    cache.mkdir()
    original = source / "report.pptx"
    original.write_bytes(b"new version")
    for prefix, raw in (("old", b"old version"), ("new", b"new version")):
        body = ("# " + prefix).encode()
        (cache / (prefix + ".md")).write_bytes(body)
        (cache / (prefix + ".json")).write_text(json.dumps({
            "original_name": original.name, "converter": "markitdown-0.1.6-v2",
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "markdown": prefix + ".md", "markdown_sha256": hashlib.sha256(body).hexdigest(),
        }), encoding="utf-8")
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.setattr(sys, "argv", ["package_preconverted.py", str(source), str(cache), str(output)])
    runpy.run_path(str(scripts / "package_preconverted.py"), run_name="__main__")
    entries = json.loads((output / "manifest.json").read_text(encoding="utf-8"))["files"]
    assert len(entries) == 1
    assert entries[0]["markdown"] == "markdown/new.md"
