"""Run a model's existing commands from its own development folder."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "shared" / ".data-cache"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("codex", "antigravity_v3", "antigravity_v4"))
    parser.add_argument("script", help="Python filename in the model folder, or test")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    folder = ROOT / "models" / options.model
    if options.script == "test":
        command = ["-m", "unittest", "discover", "-s", "tests"]
    elif options.script in {p.name for p in folder.glob("*.py") if p.is_file()}:
        command = [options.script]
    else:
        parser.error(f"Unknown script for {options.model}: {options.script}")

    if options.script == "prepare_addons.py" and not any(
        arg.split("=", 1)[0] == "--cache" for arg in options.args
    ):
        command.extend(["--cache", str(CACHE)])

    env = os.environ.copy()
    deps = CACHE / "deps"
    if deps.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(deps), env.get("PYTHONPATH"))))
    return subprocess.run(
        [sys.executable, "-B", *command, *options.args], cwd=folder, env=env
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
