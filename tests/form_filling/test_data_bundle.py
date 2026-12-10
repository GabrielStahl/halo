"""`train/data_bundle.py`: a bundle verifies against its manifest, and a changed byte, a missing file, a wrong row
count or an unrecorded name makes `verify` exit non-zero; the checked-in manifest covers what the recipes read."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from train import data_bundle

pytestmark = pytest.mark.cpu

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "train" / "data_bundle.py"
ROWS = [b'{"messages": [{"role": "user", "content": "Hallo"}]}\n', b'{"messages": []}\n', b"\n"]


@pytest.fixture
def bundle(tmp_path):
    """(source dir, manifest path): two recorded files and a set naming one of them."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "train.jsonl").write_bytes(b"".join(ROWS))
    (src / "report.json").write_bytes(b'{"overlap": 0}\n')
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("# header kept\nmodel: {}\nfiles: {}\nsets:\n  small: [train.jsonl]\n")
    _run("--manifest", manifest, "record", src, "train.jsonl", "report.json")
    return src, manifest


def _run(*args, check=True):
    result = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)
    if check:
        assert result.returncode == 0, result.stderr
    return result


def test_record_counts_rows_and_keeps_the_header(bundle):
    _, manifest = bundle
    assert manifest.read_text().startswith("# header kept\n")
    files = yaml.safe_load(manifest.read_text())["files"]
    assert files["train.jsonl"]["rows"] == 2 and files["train.jsonl"]["size"] == len(b"".join(ROWS))
    assert "rows" not in files["report.json"]


def test_build_copies_the_set_and_the_copy_verifies(bundle, tmp_path):
    src, manifest = bundle
    out = tmp_path / "bundle"
    _run("--manifest", manifest, "build", src, out, "--set", "small")
    assert sorted(p.name for p in out.iterdir()) == ["train.jsonl"]
    assert _run("--manifest", manifest, "verify", out, "--set", "small").returncode == 0


def test_a_changed_byte_fails(bundle):
    src, manifest = bundle
    data = bytearray((src / "train.jsonl").read_bytes())
    data[10] ^= 1  # same size, same rows
    (src / "train.jsonl").write_bytes(bytes(data))
    result = _run("--manifest", manifest, "verify", src, "--files", "train.jsonl", check=False)
    assert result.returncode == 1 and "train.jsonl: sha256" in result.stderr


def test_a_changed_byte_in_an_unrequired_manifest_file_fails(bundle):
    src, manifest = bundle
    (src / "report.json").write_bytes(b'{"overlap": 1}\n')
    result = _run("--manifest", manifest, "verify", src, "--files", "train.jsonl", check=False)
    assert result.returncode == 1 and "report.json: sha256" in result.stderr


def test_a_missing_file_fails(bundle):
    src, manifest = bundle
    (src / "train.jsonl").unlink()
    result = _run("--manifest", manifest, "verify", src, "--set", "small", check=False)
    assert result.returncode == 1 and "train.jsonl: missing" in result.stderr


def test_a_wrong_row_count_fails(bundle):
    src, manifest = bundle
    entries = yaml.safe_load(manifest.read_text())
    entries["files"]["train.jsonl"]["rows"] = 3
    data_bundle.save_manifest(entries, manifest)
    result = _run("--manifest", manifest, "verify", src, "--files", "train.jsonl", check=False)
    assert result.returncode == 1 and "train.jsonl: rows is 2, the manifest says 3" in result.stderr


def test_an_unrecorded_name_fails(bundle):
    src, manifest = bundle
    (src / "new.jsonl").write_bytes(ROWS[0])
    result = _run("--manifest", manifest, "verify", src, "--files", "new.jsonl", check=False)
    assert result.returncode == 1 and "new.jsonl: not in the manifest" in result.stderr


def test_build_refuses_a_bad_source(bundle, tmp_path):
    src, manifest = bundle
    (src / "train.jsonl").write_bytes(ROWS[0])
    result = _run("--manifest", manifest, "build", src, tmp_path / "bundle", "--set", "small", check=False)
    assert result.returncode == 1 and not (tmp_path / "bundle").exists()


def test_verify_model_checks_the_snapshot(tmp_path):
    rev = "a" * 40
    snapshot = tmp_path / "hub" / "models--org--m" / "snapshots" / rev
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_bytes(b"{}")
    manifest = tmp_path / "manifest.yaml"
    entry = data_bundle.file_entry(snapshot / "config.json")
    model = {"id": "org/m", "revision": rev, "files": {"config.json": entry}}
    manifest.write_text(yaml.safe_dump({"model": model, "files": {}, "sets": {}}))
    _run("--manifest", manifest, "verify-model", "--hf-home", tmp_path, "--revision", rev)
    (snapshot / "config.json").write_bytes(b"[]")
    assert _run("--manifest", manifest, "verify-model", "--hf-home", tmp_path, check=False).returncode == 1
    other = _run("--manifest", manifest, "verify-model", "--hf-home", tmp_path, "--revision", "b" * 40, check=False)
    assert other.returncode == 1 and "pins org/m@" in other.stderr


@pytest.mark.parametrize("recipe", sorted((REPO / "train").glob("sft-v[0-9]*.yaml")), ids=lambda p: p.name)
def test_manifest_pins_what_the_recipes_read(recipe):
    """Every recipe's base model revision is the manifest's; the training files of v2 and v3.1, which run_all.sh
    reproduces, are recorded."""
    manifest = data_bundle.load_manifest()
    text = recipe.read_text()
    revision = re.search(r"^model_revision: *([0-9a-f]+)", text, re.M)
    if revision:
        assert revision.group(1) == manifest["model"]["revision"]
    assert "tokenizer.json" in manifest["model"]["files"] and "chat_template.jinja" in manifest["model"]["files"]
    if recipe.stem in ("sft-v2", "sft-v31"):
        (data,) = re.findall(r"^- /mnt/halo/data/(\S+\.jsonl)$", text, re.M)
        assert manifest["sets"][f"{recipe.stem}-train"] == [data] and data in manifest["files"]
