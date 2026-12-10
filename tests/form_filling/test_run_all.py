"""`train/run_all.sh`: the default recipe is SFT v3.1 and its export is the recorded export command over recorded files; a
dry run plans every stage and writes nothing; v2 stays reachable; and the generation batches select the train cases
the stored batches hold."""

import functools
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from gen import profiles
from gen.sft_data import select_cases
from train import data_bundle

pytestmark = pytest.mark.cpu

SCRIPT = Path(__file__).resolve().parents[2] / "train" / "run_all.sh"
# (conversations, first and last case index) of each stored batch of the training data. The v2 batches' arguments
# are the recorded ones verbatim; the earlier four, two of them read back from these indices, are checked here.
STORED_BATCHES = {
    "sft_batch1": (1000, 0, 999),
    "sft_batch2": (2000, 1000, 2999),
    "sft_batch3": (1600, 3150, 5549),
    "sft_batch4": (536, 5564, 10331),
    "sft_v2_batch1": (2388, 12558, 16557),
    "sft_v2_batch2": (1000, 16560, 24555),
}
V3_BATCHES = ("sft_v3_pilot", "sft_v3_train_only", "sft_v3_seen")


def _dry_run(tmp_path, *args, **env):
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "DATA_DIR": str(tmp_path / "data"), **env}
    result = subprocess.run(
        ["bash", str(SCRIPT), "--dry-run", *args], env=env, capture_output=True, text=True, check=True
    )
    return result.stdout


def _command(out, stage):
    """The one command `stage` plans in a dry run's output."""
    (line,) = [line for line in out.splitlines() if line.startswith(f"[{stage}] $ ")]
    return line.removeprefix(f"[{stage}] $ ")


def _script_list(name):
    body = re.search(rf"^{name}=\((.*?)\)$", SCRIPT.read_text(), re.S | re.M).group(1)
    return shlex.split(body, comments=True)


def _parse_batch(args):
    """(n, offset, where, planned) from a batch's gen.sft_data arguments."""
    parsed, current = {"--n": [], "--offset": [], "--where": [], "--planned": []}, None
    for word in shlex.split(args):
        if word.startswith("--"):
            current = word
        else:
            parsed[current].append(word)
    return int(parsed["--n"][0]), int(parsed["--offset"][0]), parsed["--where"], parsed["--planned"]


def test_dry_run_plans_every_stage_and_writes_nothing(tmp_path):
    out = _dry_run(tmp_path)
    for stage in _script_list("STAGES"):
        assert f"[{stage}] " in out, stage
    # The six v2-era batches one by one, then train/gen_v3.sh for the v3 batches and general_skills_v3.
    assert out.count("[generate] $ ") == len(STORED_BATCHES) + 1
    generate = [line for line in out.splitlines() if line.startswith("[generate] $ ")]
    assert generate[-1].endswith(" bash train/gen_v3.sh")
    assert "[select] skip:" in out
    assert list(tmp_path.iterdir()) == []


def test_default_recipe_is_v31_at_the_pinned_step(tmp_path):
    out = _dry_run(tmp_path, "--from", "train", "--to", "merge")
    assert out.startswith(
        "run_all: train/sft-v31.yaml seed 42 -> /mnt/halo/checkpoints/sft-v31/checkpoint-100-merged "
    )
    assert "python scripts/training/sft.py /project/train/sft-v31.yaml " in _command(out, "train")
    assert "--output_dir=/mnt/halo/checkpoints/sft-v31'" in _command(out, "train")
    merge = _command(out, "merge")
    assert "--adapter_dir /mnt/halo/checkpoints/sft-v31/checkpoint-100 " in merge
    assert "scale_adapter" not in merge
    assert "- /mnt/halo/data/sft_v31.jsonl\n" in (SCRIPT.parent / "sft-v31.yaml").read_text()


def test_v31_data_stages_run_the_recorded_commands(tmp_path):
    """The skill merge, export and dedup as they were run for v3.1, word for word."""
    d = tmp_path / "data"
    out = _dry_run(tmp_path, "--from", "distill", "--to", "dedup")
    old = " ".join(f"{d}/{name}.jsonl" for name in STORED_BATCHES)
    new = " ".join(f"{d}/{name}.jsonl" for name in V3_BATCHES)
    assert _command(out, "export") == (
        f"python3 -m gen.export_sft {new} --old {old} --old-rows 720 --general {d}/general_v2.jsonl "
        f"--skills {d}/general_skills_v31.jsonl --out {d}/sft_v31.jsonl --dedup-out {d}/sft_v31_dedup.jsonl "
        f"> {d}/sft_v31.report"
    )
    assert _command(out, "skills") == (
        f"python3 -m gen.general_skills merge-math --skills {d}/general_skills_v3.jsonl "
        f"--math {d}/general_skills_v31_math.jsonl --out {d}/general_skills_v31.jsonl > {d}/general_skills_v31.report"
    )
    splits = " ".join(f"eval/data/{s}.jsonl" for s in ("dev", "dev_unseen", "dev_unseen2", "test"))
    assert _command(out, "dedup") == (
        f"python3 -m gen.dedup {splits} {d}/sft_v31_dedup.jsonl > {d}/sft_v31_dedup_report.json"
    )
    assert "distill-math --sources /mnt/halo/data/v3src" in _command(out, "distill")


def test_every_file_the_v31_data_stages_read_is_a_recorded_source(tmp_path):
    d = tmp_path / "data"
    out = _dry_run(tmp_path, "--from", "skills", "--to", "export")
    read = set()
    for stage in ("skills", "export"):
        words = shlex.split(_command(out, stage).split(" --out ")[0])
        read |= {Path(w).name for w in words if w.startswith(f"{d}/")}
    manifest = data_bundle.load_manifest()
    assert read == set(manifest["sets"]["sft-v31-sources"])
    assert all(name in manifest["files"] for name in read)
    assert manifest["sets"]["sft-v31-train"] == ["sft_v31.jsonl"] and "sft_v31.jsonl" in manifest["files"]


def test_stored_data_is_reused_unless_asked(tmp_path):
    """Without --regenerate or --distill a missing input stops the run before any API or GPU call."""
    data = tmp_path / "data"
    data.mkdir()
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "DATA_DIR": str(data), "MODAL": "false"}
    for stage, option in (("generate", "--regenerate"), ("distill", "--distill")):
        result = subprocess.run(
            ["bash", str(SCRIPT), "--from", stage, "--to", stage], env=env, capture_output=True, text=True
        )
        assert result.returncode == 1 and f"pass {option}" in result.stderr, stage
        assert f"[{stage}] $" not in result.stdout


def test_v2_recipe_reproduces_v2(tmp_path):
    d = tmp_path / "data"
    out = _dry_run(tmp_path, "--from", "distill", "--to", "merge", RECIPE="train/sft-v2.yaml")
    batches = " ".join(f"{d}/{name}.jsonl" for name in STORED_BATCHES)
    assert _command(out, "export") == (
        f"python3 -m gen.export_sft {batches} --general {d}/general_v2.jsonl --out {d}/sft_v2.jsonl "
        f"--dedup-out {d}/sft_v2_dedup.jsonl > {d}/sft_v2.report"
    )
    assert "[distill] skip:" in out and "[skills] skip:" in out
    assert "--adapter_dir /mnt/halo/checkpoints/sft-v2/checkpoint-146 " in _command(out, "merge")


def test_scale_merges_a_scaled_copy_of_the_adapter(tmp_path):
    out = _dry_run(tmp_path, "--from", "merge", "--to", "general_check", SCALE="0.8", STEP="100")
    merge = _command(out, "merge")
    trained = "/mnt/halo/checkpoints/sft-v31/checkpoint-100"
    copy = f"{trained}-scale0.8"
    assert f"train/scale_adapter.py --adapter {trained} --scale 0.8 --out {copy} " in merge
    assert merge.index("scale_adapter.py") < merge.index("merge_peft_adapters.py")
    assert f"--adapter_dir {copy} --output_dir {copy}-merged " in merge
    assert f"--model {copy}-merged --require-clean-stops --out /mnt/halo/results/run_all-sft-v31-100-scale0.8;" in out
    for bad in ("0", "-1", "x"):
        result = subprocess.run(
            ["bash", str(SCRIPT), "--dry-run"],
            env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "SCALE": bad},
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2 and "SCALE must be a positive number" in result.stderr, bad


def test_seed_override_reaches_training_and_gets_its_own_run(tmp_path):
    out = _dry_run(tmp_path, "--seed", "7", "--from", "train", "--to", "merge")
    assert "--seed=7 --output_dir=/mnt/halo/checkpoints/sft-v31-seed7" in _command(out, "train")
    assert "--adapter_dir /mnt/halo/checkpoints/sft-v31-seed7/checkpoint-100 " in out
    assert "[generate]" not in out


def test_batches_select_the_stored_cases(monkeypatch):
    batches = {name: _parse_batch(args) for name, args in (e.split("|", 1) for e in _script_list("BATCHES"))}
    assert sorted(batches) == sorted(STORED_BATCHES)
    checked = {name: spec for name, spec in batches.items() if not name.startswith("sft_v2")}
    # Each train case parses its form again; one parse per form keeps this test to seconds.
    monkeypatch.setattr(profiles, "load_form", functools.lru_cache(maxsize=None)(profiles.load_form))
    train = profiles.build_split("train", max(n + offset for n, offset, _, _ in checked.values()))
    for name, (n, offset, where, planned) in checked.items():
        cases = select_cases(train[offset : offset + n], where, planned)
        indices = [int(case["case_id"].rsplit("-", 1)[1]) for case in cases]
        assert (len(cases), indices[0], indices[-1]) == STORED_BATCHES[name], name


def test_bundle_volume_and_train_args_reach_the_jobs(tmp_path):
    bundle = tmp_path / "b"
    env = {"VOLUME": "halo-smoke-x", "STEP": "10", "TRAIN_ARGS": "--max_steps=10 --save_steps=10"}
    out = _dry_run(tmp_path, "--bundle", str(bundle), "--from", "upload", "--to", "merge", **env)
    assert f"[bundle] $ python3 train/data_bundle.py verify {bundle} --files sft_v31.jsonl" in out
    assert f"put --force halo-smoke-x {bundle}/sft_v31.jsonl data/sft_v31.jsonl" in out
    train = _command(out, "train")
    assert "python train/data_bundle.py verify /mnt/halo/data --files sft_v31.jsonl && cd /workspace" in train
    assert train.endswith("--output_dir=/mnt/halo/checkpoints/sft-v31 --max_steps=10 --save_steps=10'")
    assert "--adapter_dir /mnt/halo/checkpoints/sft-v31/checkpoint-10 " in out
    assert "--base_revision fb3313d27dd71163eb24636a1845883489b542f2" in out
    assert not bundle.exists()


def test_a_bundle_run_that_exports_verifies_the_sources(tmp_path):
    bundle = tmp_path / "b"
    out = _dry_run(tmp_path, "--bundle", str(bundle), "--from", "export", "--to", "dedup")
    assert f"[bundle] $ python3 train/data_bundle.py verify {bundle} --set sft-v31-sources" in out


def test_a_bundle_that_fails_verification_stops_before_any_stage(tmp_path):
    bundle = tmp_path / "b"
    bundle.mkdir()
    (bundle / "sft_v31.jsonl").write_text('{"messages": []}\n')
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "MODAL": "false"}
    result = subprocess.run(
        ["bash", str(SCRIPT), "--bundle", str(bundle), "--from", "upload", "--to", "upload"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1 and "MISMATCH sft_v31.jsonl" in result.stderr
    assert "[upload]" not in result.stdout


def test_eval_stages_score_the_pick_rule_slices_with_clean_stops(tmp_path):
    out = _dry_run(tmp_path, "--from", "eval", "--to", "general_check")
    evals = _command(out, "eval")
    for split in ("dev_unseen", "dev_unseen2"):
        assert f"--split {split} --citizen scripted_hard" in evals
    assert evals.count("--require-clean-stops") >= 5
    assert "--require-clean-stops" in _command(out, "general_check")
