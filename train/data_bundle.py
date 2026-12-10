"""The data bundle: every file a training run reads, checked against `train/data_manifest.yaml` (sha256, size, rows).

python3 train/data_bundle.py build ~/halo-data BUNDLE --set sft-v2-train   # copy a set, then verify the copy
python3 train/data_bundle.py verify DIR [--set S] [--files F ...]          # exit 1 on any mismatch
python3 train/data_bundle.py record ~/halo-data F ...                      # write F's entries into the manifest
python3 train/data_bundle.py record-model                                  # the base model's files, from the Hub
python train/data_bundle.py verify-model [--model ID --revision R]         # the HF cache against the manifest
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

import yaml

MANIFEST = Path(__file__).resolve().with_name("data_manifest.yaml")
HUB = "https://huggingface.co"
CHUNK = 1 << 24


def load_manifest(path=MANIFEST):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def save_manifest(manifest, path=MANIFEST):
    """Writes `manifest` under the file's leading comment block, which `yaml` would drop."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True) if path.exists() else []
    body = next((i for i, line in enumerate(lines) if not line.startswith("#")), len(lines))
    header = "".join(lines[:body])
    path.write_text(header + yaml.safe_dump(manifest, sort_keys=False, width=120), encoding="utf-8")


def file_entry(path):
    """sha256, size and, for a .jsonl file, its row count (non-blank lines)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    entry = {"sha256": digest.hexdigest(), "size": Path(path).stat().st_size}
    if Path(path).suffix == ".jsonl":
        with open(path, "rb") as f:
            entry["rows"] = sum(1 for line in f if line.strip())
    return entry


def select(manifest, set_name=None, files=()):
    """The files of set `set_name` (if given), then `files`, each once."""
    if set_name is not None and set_name not in manifest["sets"]:
        raise SystemExit(f"no set {set_name!r} in the manifest (sets: {', '.join(manifest['sets'])})")
    return list(dict.fromkeys([*(manifest["sets"][set_name] if set_name else []), *files]))


def check(directory, required, manifest):
    """One line per mismatch, empty when none: each `required` file must be in `directory` and match its manifest
    entry (a name the manifest does not list is a mismatch), and so must every other manifest file the directory
    holds. Files the manifest does not list are ignored."""
    present = [name for name in manifest["files"] if (Path(directory) / name).is_file() and name not in required]
    problems = []
    for name in [*required, *present]:
        expected, path = manifest["files"].get(name), Path(directory) / name
        if expected is None:
            problems.append(f"{name}: not in the manifest (record it with `data_bundle.py record`)")
        elif not path.is_file():
            problems.append(f"{name}: missing from {directory}")
        else:
            actual = file_entry(path)
            problems += [
                f"{name}: {key} is {actual.get(key)}, the manifest says {expected[key]}"
                for key in ("size", "rows", "sha256")
                if key in expected and actual.get(key) != expected[key]
            ]
    return problems


def _report(problems, what):
    for line in problems:
        print(f"MISMATCH {line}", file=sys.stderr)
    if problems:
        raise SystemExit(1)
    print(f"ok: {what}")


def cmd_verify(args):
    manifest = load_manifest(args.manifest)
    problems = check(args.directory, select(manifest, args.set, args.files), manifest)
    _report(problems, f"every manifest file in {args.directory} matches, the required ones included")


def cmd_build(args):
    manifest = load_manifest(args.manifest)
    names = select(manifest, args.set, args.files)
    if not names:
        raise SystemExit("name the bundle's files with --set or --files")
    _report(check(args.source, names, manifest), f"{len(names)} source files match")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(Path(args.source) / name, out / name)  # keeps mtimes, so run_all's freshness order holds
    _report(check(out, names, manifest), f"bundle {out}: {len(names)} files")


def cmd_record(args):
    manifest = load_manifest(args.manifest)
    for name in args.files:
        manifest["files"][name] = file_entry(Path(args.source) / name)
        print(f"recorded {name}: {manifest['files'][name]}")
    save_manifest(manifest, args.manifest)


def _hub_sha256(model, revision, entry):
    if "lfs" in entry:
        return entry["lfs"]["oid"]
    with urllib.request.urlopen(f"{HUB}/{model}/resolve/{revision}/{entry['path']}") as response:
        return hashlib.sha256(response.read()).hexdigest()


def cmd_record_model(args):
    manifest = load_manifest(args.manifest)
    model, revision = args.model or manifest["model"]["id"], args.revision or manifest["model"]["revision"]
    with urllib.request.urlopen(f"{HUB}/api/models/{model}/tree/{revision}") as response:
        tree = [e for e in json.load(response) if e["type"] == "file"]
    files = {e["path"]: {"sha256": _hub_sha256(model, revision, e), "size": e["size"]} for e in tree}
    manifest["model"] = {"id": model, "revision": revision, "files": files}
    save_manifest(manifest, args.manifest)
    print(f"recorded {model}@{revision}: {len(files)} files")


def cmd_verify_model(args):
    manifest = load_manifest(args.manifest)
    model = manifest["model"]
    if (args.model or model["id"], args.revision or model["revision"]) != (model["id"], model["revision"]):
        raise SystemExit(
            f"asked for {args.model}@{args.revision}, the manifest pins {model['id']}@{model['revision']}"
        )
    hf_home = Path(args.hf_home or os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface")
    snapshot = hf_home / "hub" / f"models--{model['id'].replace('/', '--')}" / "snapshots" / model["revision"]
    problems = []
    for name, expected in model["files"].items():
        path = snapshot / name
        if not path.is_file():
            problems.append(f"{name}: missing from {snapshot}")
            continue
        actual = file_entry(path)
        problems += [
            f"{name}: {key} is {actual[key]}, the manifest says {expected[key]}"
            for key in ("size", "sha256")
            if actual[key] != expected[key]
        ]
    _report(problems, f"{model['id']}@{model['revision']}: {len(model['files'])} files match")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=MANIFEST)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("verify", help="check a directory's files against the manifest")
    p.add_argument("directory")
    p.add_argument("--set")
    p.add_argument("--files", nargs="+", default=[])
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("build", help="copy the selected files into a bundle directory and verify it")
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("--set")
    p.add_argument("--files", nargs="+", default=[])
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("record", help="write the entries of files into the manifest")
    p.add_argument("source")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_record)

    for name, func, help_ in (
        ("record-model", cmd_record_model, "the base model's files from the Hub"),
        ("verify-model", cmd_verify_model, "check the HF cache's snapshot"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--model")
        p.add_argument("--revision")
        if name == "verify-model":
            p.add_argument("--hf-home")
        p.set_defaults(func=func)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
