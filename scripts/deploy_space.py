"""Stage the dashboard Space and push it to the Hub as one commit (ADR-0012).

    HF_TOKEN=... uv run python scripts/deploy_space.py SathapanaC/gridcast [--dry-run]

The Space holds a copy of what it needs from this repository: space/Dockerfile and
space/README.md at its root, with pyproject.toml, uv.lock, src/ and app/. Files the Space
holds that are not staged are deleted, so the Space is exactly what main holds.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPY = ["pyproject.toml", "uv.lock", "src/gridcast", "app"]


def stage(dest: Path) -> list[str]:
    shutil.copy(ROOT / "space" / "Dockerfile", dest / "Dockerfile")
    shutil.copy(ROOT / "space" / "README.md", dest / "README.md")
    for rel in COPY:
        src = ROOT / rel
        if src.is_dir():
            shutil.copytree(src, dest / rel, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(src, dest / rel)
    return sorted(
        str(p.relative_to(dest)).replace("\\", "/") for p in dest.rglob("*") if p.is_file()
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("space", help="owner/name of the Space")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        files = stage(Path(tmp))
        print(f"{len(files)} files staged for {args.space} at {sha or 'unknown commit'}")
        if args.dry_run:
            print("\n".join(files))
            return
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
        info = api.upload_folder(
            repo_id=args.space,
            repo_type="space",
            folder_path=tmp,
            commit_message=f"Deploy from github main @ {sha}",
            delete_patterns=["*"],
        )
        print(f"pushed: {info.commit_url}")


if __name__ == "__main__":
    main()
