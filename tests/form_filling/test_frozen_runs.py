"""`train/rerun_frozen.sh` and `train/final_runs.sh` with a fake `modal` and `python3`: which rows, splits, citizens
and seeds they run, that only the final runs touch test and fresh, and that the final runs split into one resumable
job per model and split whose results reach the Volume after every run."""

import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from eval.scoring import RULE_PRESETS
from gen.profiles import FRESH_DEFAULT_SIZE

pytestmark = pytest.mark.cpu

REPO = Path(__file__).resolve().parents[2]
FAKE = '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$LOG"\n'
# `modal volume get` serves the folder's COMMIT file as STORED_COMMIT says (unset: none; HEAD: this checkout's;
# broken: an unreadable Volume); with FAIL_GPU a GPU job fails.
FAKE_MODAL = (
    FAKE
    + """if [ "$1 $2" = "volume get" ]; then
  case "${STORED_COMMIT:-}" in
    "") echo "Error: path \\"/$4\\" does not exist" >&2; exit 1 ;;
    HEAD) git rev-parse HEAD ;;
    broken) echo "Error: connection refused" >&2; exit 1 ;;
    *) echo "$STORED_COMMIT" ;;
  esac
  exit 0
fi
if [ -n "${FAIL_GPU:-}" ] && [[ "$*" == *"--gpu H200"* ]]; then exit 1; fi
"""
)
FAKE_SLEEP = '#!/usr/bin/env bash\nprintf "sleep %s\\n" "$*" >> "$LOG"\n'
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
OURS = "/mnt/halo/checkpoints/sft-v31/checkpoint-100-merged"
FINAL = "/mnt/halo/results/final-g1_proposed"
REHEARSAL = {"RESULTS_NAME": "rehearsal-t", "SPLITS": "dev", "SEEDS": "1", "CITIZENS": "scripted_hard", "LIMIT": "3"}


def _run(tmp_path, script, *args, env=None):
    """The script's exit status, stderr and raw fake-tool log, run from a one-commit copy of what it reads."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    for tool, body in (("modal", FAKE_MODAL), ("python3", FAKE), ("sleep", FAKE_SLEEP)):
        (bin_dir / tool).write_text(body)
        (bin_dir / tool).chmod(0o755)
    log = tmp_path / "log"
    log.touch()
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path), "LOG": str(log), **(env or {})}
    # The scripts refuse uncommitted changes, so they run from a one-commit copy.
    repo = tmp_path / "repo"
    (repo / "train").mkdir(parents=True)
    shutil.copy(REPO / "train" / script, repo / "train" / script)
    (repo / "eval" / "data").mkdir(parents=True)
    for split in REPO.glob("eval/data/*.jsonl"):
        shutil.copy(split, repo / "eval" / "data" / split.name)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "copy"]):
        subprocess.run([*git, *command], check=True, capture_output=True)
    result = subprocess.run(["bash", f"train/{script}", *args], cwd=repo, env=env, capture_output=True, text=True)
    return result.returncode, result.stderr, log.read_text()


def _plan(tmp_path, script, *args, env=None):
    """Every eval command the script would run, one per line, and the raw fake-tool log."""
    rc, stderr, text = _run(tmp_path, script, *args, env=env)
    assert rc == 0, stderr
    # A Modal job passes its runs as one --cmd; the API rows reach the fake python3 one run per line. The intervals
    # job's completeness checks run nothing.
    pieces = [c.strip() for c in re.split(r";|\n", text)]
    return [c for c in pieces if "eval.run" in c and "--check-complete" not in c], text


def _jobs(log):
    """(timeout in minutes, --cmd) of each GPU job the script started."""
    pattern = r"^run train/modal_app.py --gpu H200 --timeout-min (\d+) --cmd (.*)$"
    return [(int(m.group(1)), m.group(2)) for m in re.finditer(pattern, log, re.M)]


def _field(command, flag):
    match = re.search(rf"{flag} (\S+)", command)
    return match.group(1) if match else None


def _timeout_min(dialogs, statics, runs):
    """1.5 x (8.2 s per dialog, 0.7 s per static transcript, 60 s per run) plus 10 min to start, as the script
    rounds it."""
    seconds = (dialogs * 82 + statics * 7) // 10 + runs * 60
    return (3 * seconds // 2 + 59) // 60 + 10


def test_rerun_covers_every_dev_scoreboard_row_and_never_a_held_out_split(tmp_path):
    commands, _ = _plan(tmp_path, "rerun_frozen.sh", "g1_proposed", "/mnt/halo/checkpoints/sft-v3-merged")
    rows = Counter((_field(c, "--model"), _field(c, "--prompt")) for c in commands)
    assert rows == {
        (BASE, "standard"): 24,
        (BASE, "best"): 24,
        ("/mnt/halo/checkpoints/sft-v1-merged", "standard"): 24,
        ("/mnt/halo/checkpoints/sft-v2/checkpoint-146-merged", "standard"): 24,
        ("/mnt/halo/checkpoints/sft-v3-merged", "standard"): 24,
        ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "best"): 24,
        ("mistral-large-2512", "standard"): 24,
    }
    dialogs = [c for c in commands if "--task static" not in c]
    cells = Counter((_field(c, "--split"), _field(c, "--citizen"), _field(c, "--seed")) for c in dialogs)
    assert len(cells) == 3 * 2 * 3 and set(cells.values()) == {7}
    assert {_field(c, "--split") for c in commands} == {"dev", "dev_unseen", "dev_unseen2"}
    assert all("EVAL_GIT_COMMIT=" in c for c in commands if "--api-base-url" not in c)


def test_final_runs_run_test_and_fresh_and_write_the_manifest(tmp_path):
    commands, log = _plan(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS, f"{BASE},best")
    assert Counter(_field(c, "--model") for c in commands) == {BASE: 36, OURS: 18}
    assert {_field(c, "--split") for c in commands} == {"test", "fresh"}
    assert all("--require-clean-stops" in c for c in commands if OURS in c)
    assert not any("--require-clean-stops" in c for c in commands if BASE in c)
    cells = Counter(tuple(_field(c, f) for f in ("--split", "--task", "--citizen", "--seed")) for c in commands)
    assert len(cells) == (2 + 1) * 2 * 3 and set(cells.values()) == {3}
    assert {split for split, task, _, _ in cells if task == "static"} == {"test"}
    assert all(f"--out {FINAL} " in c and "--limit" not in c for c in commands)
    pairs = re.findall(r"--pair (\S+) (\S+)", log)
    assert pairs == [
        ("checkpoint-100-merged", "Ministral-3-8B-Instruct-2512-BF16"),
        ("Ministral-3-8B-Instruct-2512-BF16+best", "Ministral-3-8B-Instruct-2512-BF16"),
    ]
    assert f"--results {FINAL} " in log and f"--manifest {FINAL}/manifest.json" in log


def test_final_runs_start_one_job_per_model_and_split(tmp_path):
    _, log = _plan(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS)
    per_job = [
        {(_field(c, "--model"), _field(c, "--split")) for c in cmd.split(";") if "eval.run" in c}
        for _, cmd in _jobs(log)
    ]
    assert sorted(cell for cells in per_job for cell in cells) == sorted(
        (model, split) for model in (BASE, OURS) for split in ("test", "fresh")
    )
    assert all(len(cells) == 1 for cells in per_job)
    # The intervals job runs after the GPU jobs, on CPU.
    assert log.rstrip().splitlines()[-1].startswith("run train/modal_app.py --gpu none ")


def test_every_final_run_skips_when_complete_and_commits_the_volume_after_it(tmp_path):
    _, log = _plan(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS)
    for _, cmd in _jobs(log):
        steps = [s.strip() for s in cmd.split(";")]
        runs = [i for i, s in enumerate(steps) if "eval.run" in s]
        assert runs and all("--skip-complete" in steps[i] and steps[i].endswith("|| rc=1") for i in runs)
        assert all(steps[i + 1] == 'touch "$HALO_COMMIT_REQUEST"' for i in runs)
        assert steps[0] == "export HF_HUB_OFFLINE=1" and steps[-1] == "exit $rc"


def test_final_job_timeouts_follow_the_counts(tmp_path):
    _, log = _plan(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS)
    timeouts = {(_field(cmd, "--model"), _field(cmd, "--split")): minutes for minutes, cmd in _jobs(log)}
    test = _timeout_min(6 * 150, 6 * 150, 12)
    fresh = _timeout_min(6 * FRESH_DEFAULT_SIZE, 0, 6)
    assert timeouts == {(BASE, "test"): test, (OURS, "test"): test, (BASE, "fresh"): fresh, (OURS, "fresh"): fresh}
    assert f"FRESH_CASES={FRESH_DEFAULT_SIZE} " in (REPO / "train" / "final_runs.sh").read_text()


def test_a_dev_rehearsal_passes_split_seeds_citizens_and_limit_through(tmp_path):
    commands, log = _plan(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS, env=REHEARSAL)
    assert len(commands) == 2 * 2  # per model one dialog and one static run
    cells = {tuple(_field(c, f) for f in ("--split", "--seed", "--citizen", "--limit")) for c in commands}
    assert cells == {("dev", "1", "scripted_hard", "3")}
    assert all("--out /mnt/halo/results/rehearsal-t " in c for c in commands)
    assert {minutes for minutes, _ in _jobs(log)} == {_timeout_min(3, 3, 2)}
    # eval.intervals pools no --limit run, so a limited rehearsal stops after the GPU jobs.
    assert "final-" not in log and "eval.intervals" not in log


def test_an_unlimited_rehearsal_gets_intervals_but_no_manifest(tmp_path):
    env = {k: v for k, v in REHEARSAL.items() if k != "LIMIT"}
    _, log = _plan(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS, env=env)
    assert "--results /mnt/halo/results/rehearsal-t " in log
    assert "final-" not in log and "--manifest" not in log


@pytest.mark.parametrize(
    "env, message",
    [
        ({"LIMIT": "3"}, "takes only the registered runs"),
        ({"SEEDS": "1"}, "takes only the registered runs"),
        ({"SPLITS": "dev"}, "holds only test and fresh"),
        ({**REHEARSAL, "SPLITS": "dev fresh"}, "fresh runs only as the finals"),
        ({**REHEARSAL, "SPLITS": "test"}, "test runs only as the finals"),
        ({"RESULTS_NAME": "final-x"}, "must be final-g1_proposed or rehearsal-"),
        ({**REHEARSAL, "LIMIT": "0"}, "LIMIT must be a positive integer"),
    ],
)
def test_final_runs_refuse_a_layout_that_would_mix_with_the_finals(tmp_path, env, message):
    rc, stderr, log = _run(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS, env=env)
    assert rc == 2 and message in stderr
    assert log == ""


def _cpu_cmd(log):
    (line,) = [line for line in log.splitlines() if line.startswith("run train/modal_app.py --gpu none ")]
    return line.split(" --cmd ", 1)[1]


def _cells(commands):
    fields = ("--model", "--split", "--task", "--citizen", "--seed")
    return Counter(tuple(_field(c, f) for f in fields) for c in commands)


def test_the_manifest_needs_every_registered_run_complete(tmp_path):
    commands, log = _plan(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS, env={"SPLITS": "fresh"})
    assert {_field(c, "--split") for c in commands} == {"fresh"}
    cpu = _cpu_cmd(log)
    checks = [c.strip() for c in cpu.split(";") if "--check-complete" in c]
    assert all(c.endswith("--check-complete || missing=1") for c in checks)
    # The full registered set, test included, though this launch ran only fresh.
    full, _ = _plan(tmp_path / "full", "final_runs.sh", "g1_proposed", BASE, OURS)
    assert _cells(checks) == _cells(full) and len(checks) == 2 * (12 + 6)
    # Run the job's command with a fake `python`: a missing run of either split drops the manifest and fails.
    fake = tmp_path / "cpu-bin"
    fake.mkdir()
    (fake / "python").write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$CPU_LOG"\n'
        'if [[ "$*" == *--check-complete* && -n "$MISSING" && "$*" == *"--split $MISSING "* ]]; then exit 1; fi\n'
    )
    (fake / "python").chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    for missing, rc_expected in (("", 0), ("test", 1), ("fresh", 1)):
        cpu_log = tmp_path / f"cpu-{missing}.log"
        env = {"PATH": f"{fake}:{os.environ['PATH']}", "CPU_LOG": str(cpu_log), "MISSING": missing}
        result = subprocess.run(["bash", "-c", cpu.replace(FINAL, str(out))], env=env, capture_output=True, text=True)
        (intervals,) = [line for line in cpu_log.read_text().splitlines() if line.startswith("-m eval.intervals")]
        assert result.returncode == rc_expected, missing
        assert (f"--manifest {out}/manifest.json" in intervals) == (not missing), missing


def test_a_failed_gpu_job_gets_intervals_but_no_manifest(tmp_path):
    rc, stderr, log = _run(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS, env={"FAIL_GPU": "1"})
    assert rc == 1 and "a GPU job failed" in stderr
    cpu = _cpu_cmd(log)
    assert "eval.intervals" in cpu and "--manifest" not in cpu


def test_launches_are_staggered(tmp_path):
    _, log = _plan(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS)
    lines = [line for line in log.splitlines() if line.startswith(("sleep", "run train/modal_app.py --gpu H200"))]
    assert [line.split()[0] for line in lines] == ["run", "sleep", "run", "sleep", "run", "sleep", "run"]
    assert {line for line in lines if line.startswith("sleep")} == {"sleep 30"}


def test_a_resume_on_another_commit_is_refused_before_any_job(tmp_path):
    rc, stderr, log = _run(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS, env={"STORED_COMMIT": "abc123"})
    assert rc == 2 and "holds results of commit abc123" in stderr
    assert "git worktree add ../halo-finals abc123" in stderr
    assert "volume get halo-runs results/final-g1_proposed/COMMIT -" in log and "modal_app.py" not in log
    rc, stderr, log = _run(tmp_path / "x", "final_runs.sh", "g1_proposed", BASE, OURS, env={"STORED_COMMIT": "broken"})
    assert rc == 2 and "cannot read" in stderr and "modal_app.py" not in log


def test_a_resume_on_the_same_commit_goes_ahead_and_each_job_claims_the_folder(tmp_path):
    _, log = _plan(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS, env={"STORED_COMMIT": "HEAD"})
    commit = re.search(r"EVAL_GIT_COMMIT=(\w+)", log).group(1)
    jobs = _jobs(log)
    assert len(jobs) == 4
    for _, cmd in jobs:
        claim = cmd.split(" rc=0;")[0]
        assert f'[ "$(cat {FINAL}/COMMIT)" != {commit} ]' in claim and "exit 3" in claim
        assert claim.endswith(f"echo {commit} > {FINAL}/COMMIT;")


def test_repeated_splits_and_models_run_once(tmp_path):
    env = {"SPLITS": "test fresh test"}
    commands, log = _plan(tmp_path, "final_runs.sh", "g1_proposed", BASE, OURS, OURS, BASE, env=env)
    assert len(_jobs(log)) == 4 and set(_cells(commands).values()) == {1}
    pairs = re.findall(r"--pair (\S+) (\S+)", _cpu_cmd(log))
    assert pairs == [("checkpoint-100-merged", "Ministral-3-8B-Instruct-2512-BF16")]


@pytest.mark.parametrize(
    "args, env, message",
    [
        (("g1", BASE, OURS), {}, "unknown scoring-rules preset g1"),
        (
            ("g1_proposed", BASE, OURS),
            {**REHEARSAL, "RESULTS_NAME": "rehearsal-x/../final-g1_proposed"},
            "folder name",
        ),
        (("g1_proposed", BASE, OURS), {**REHEARSAL, "RESULTS_NAME": "rehearsal-.."}, "folder name"),
        (("g1_proposed", BASE, OURS, "/other/checkpoint-100-merged"), {}, "share the id checkpoint-100-merged"),
        (("g1_proposed", BASE, BASE), {}, "at least one other candidate"),
    ],
)
def test_final_runs_refuse_bad_presets_names_and_models(tmp_path, args, env, message):
    rc, stderr, log = _run(tmp_path, "final_runs.sh", *args, env=env)
    assert rc == 2 and message in stderr
    assert "modal_app.py" not in log


def test_the_preset_list_mirrors_the_scoring_presets():
    text = (REPO / "train" / "final_runs.sh").read_text()
    assert re.search(r'^RULE_PRESETS="(.*)"', text, re.M).group(1).split() == sorted(RULE_PRESETS)
