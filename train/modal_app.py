"""Run a command on Modal inside the public Halo image, with this repo mounted and HF weights cached on a Volume.

    modal run train/modal_app.py::download [--revision R]       # weights to the Volume, CPU only
    modal run train/modal_app.py --cmd "nvidia-smi" [--gpu H200] [--timeout-min 10]

The command runs in /project (this repo's code; Halo itself is the image's 1.3.0 at /workspace). `.env` is
passed in as a Modal secret, so keys never appear in a command. Every GPU run has a hard timeout. HALO_VOLUME names
the Volume mounted at /mnt/halo (default halo-runs; a new name creates an empty one).
"""

import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
VOLUME_ROOT = "/mnt/halo"
COMMIT_REQUEST_ENV = "HALO_COMMIT_REQUEST"
COMMIT_POLL_SECONDS = 5
REPO = Path(__file__).resolve().parents[1]
CODE_DIRS = ["train", "probe", "eval", "gen", "sim", "forms"]  # mounted at run time; missing ones are skipped

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])  # drop the NGC entrypoint script, which Modal does not need
    .env({
        "HF_HOME": f"{VOLUME_ROOT}/hf",
        "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
        "TMPDIR": f"{VOLUME_ROOT}/tmp",
        "HALO_DATA_ROOT": VOLUME_ROOT,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONPATH": "/project:/workspace",  # our code, then Halo 1.3.0 as the image ships it
    })
)
for name in CODE_DIRS:
    if (REPO / name).is_dir():
        image = image.add_local_dir(REPO / name, f"/project/{name}", ignore=["__pycache__", "*.pyc"])
# Our tests run inside Halo's tree, under its conftest (markers, --strict-markers): cd /workspace && pytest -m cpu ...
if (REPO / "tests/form_filling").is_dir():
    image = image.add_local_dir(REPO / "tests/form_filling", "/workspace/tests/form_filling", ignore=["__pycache__"])

app = modal.App("halo-form-filling")
volume = modal.Volume.from_name(os.environ.get("HALO_VOLUME", "halo-runs"), create_if_missing=True, version=2)
secrets = [modal.Secret.from_dotenv(REPO)]


def _prepare_dirs():
    for sub in ("hf/datasets", "tmp", "checkpoints", "outputs"):
        Path(VOLUME_ROOT, sub).mkdir(parents=True, exist_ok=True)


@app.function(image=image, volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=60 * 60, cpu=4)
def download(model_id: str = MODEL_ID, revision: str = "") -> str:
    """Fetch the weights into the Volume's HF cache on a CPU container, so no GPU time is spent downloading; a
    commit `revision` pins them (the recipes' `model_revision`)."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 (exists only in the image)

    _prepare_dirs()
    # The whole repo: offline, huggingface_hub refuses a snapshot that lacks any file of its commit.
    path = snapshot_download(model_id, revision=revision or None)
    volume.commit()
    return path


def _commit_on_request(request: Path, proc: subprocess.Popen):
    """Commit the Volume each time `cmd` touches `request` while it runs, so a job killed by its timeout keeps
    every result finished before then."""
    while proc.poll() is None:
        if request.exists():
            request.unlink()
            try:
                volume.commit()
                sys.stderr.write(f"volume committed at {time.strftime('%H:%M:%S')}\n")
            except Exception as error:  # noqa: BLE001 (a failed commit is retried; the command keeps running)
                sys.stderr.write(f"volume commit failed, retrying: {error!r}\n")
                request.touch()
        time.sleep(COMMIT_POLL_SECONDS)


@app.function(image=image, volumes={VOLUME_ROOT: volume}, secrets=secrets, gpu="H200", timeout=10 * 60)
def run(cmd: str) -> int:
    """Run `cmd` in /project on one GPU; files written under /mnt/halo persist on the Volume, committed at the end
    and whenever `cmd` runs `touch "$HALO_COMMIT_REQUEST"`."""
    _prepare_dirs()
    request = Path(tempfile.mkdtemp(dir="/tmp")) / "commit-request"  # TMPDIR is on the Volume
    proc = subprocess.Popen(["bash", "-lc", cmd], cwd="/project", env={**os.environ, COMMIT_REQUEST_ENV: str(request)})
    watcher = threading.Thread(target=_commit_on_request, args=(request, proc), daemon=True)
    watcher.start()
    rc = proc.wait()
    watcher.join()
    volume.commit()
    return rc


@app.local_entrypoint()
def main(cmd: str = "nvidia-smi", gpu: str = "H200", timeout_min: int = 10):
    """`--gpu none` runs on CPU only, for config checks that need the image but no GPU time."""
    print(f"running on {gpu}, timeout {timeout_min} min: {shlex.quote(cmd)}")
    rc = run.with_options(gpu=None if gpu == "none" else gpu, timeout=timeout_min * 60).remote(cmd)
    if rc != 0:
        raise SystemExit(rc)
