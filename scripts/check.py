"""Run each project in a separate process so imports cannot collide."""

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")


def run(*args, cwd=ROOT):
    print(cwd.name, *args, flush=True)
    subprocess.run(
        args, check=True, cwd=cwd, env={**env, "PYTHONPATH": str(cwd / "src")}
    )


def main():
    run(
        sys.executable,
        "-m",
        "ruff",
        "check",
        "--isolated",
        "--select",
        "F,E9",
        "--exclude",
        "*.ipynb",
        ".",
    )
    for folder in sorted(ROOT.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        if (folder / "uv.lock").exists():
            run("uv", "lock", "--check", "--offline", cwd=folder)
        for source in folder.rglob("*.py"):
            if ".venv" not in source.parts:
                compile(source.read_bytes(), str(source), "exec")
        for notebook in folder.glob("notebook*/*.ipynb"):
            assert isinstance(
                json.loads(notebook.read_text(encoding="utf-8"))["cells"], list
            )
        if folder.name.startswith(("01-", "02-", "03-", "04-", "concrete-", "shared")):
            run(sys.executable, "-m", "pytest", "-q", "tests", cwd=folder)


if __name__ == "__main__":
    main()
