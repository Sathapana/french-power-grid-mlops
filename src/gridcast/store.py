"""Archive stores: a local directory or a Hugging Face Hub dataset repo.

Both expose the same tiny API so the collector, the GitHub Actions lane and the local
Prefect stack run identical code. URIs: ``local:<dir>`` or ``hf:<owner>/<repo>``.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Protocol

import pandas as pd


class Store(Protocol):
    uri: str

    def read_bytes(self, path: str) -> bytes | None: ...

    def list(self, prefix: str) -> list[str]: ...

    def commit(self, files: dict[str, bytes], message: str) -> None: ...


def read_parquet(store: Store, path: str) -> pd.DataFrame | None:
    data = store.read_bytes(path)
    return None if data is None else pd.read_parquet(io.BytesIO(data))


def read_parquet_tree(store: Store, prefix: str) -> pd.DataFrame:
    """Concatenate every Parquet file under ``prefix`` (empty frame if none).

    The Hub store fetches the whole subtree in one snapshot call instead of one download
    per file; the revision log has a file per run.
    """
    if isinstance(store, HubStore):
        frames = store.read_tree(prefix)
    else:
        frames = [read_parquet(store, p) for p in store.list(prefix) if p.endswith(".parquet")]
    frames = [f for f in frames if f is not None and not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def read_parquet_trees(store: Store, prefixes: list[str]) -> pd.DataFrame:
    """``read_parquet_tree`` over several prefixes (one Hub snapshot call)."""
    if isinstance(store, HubStore):
        frames = store.read_trees(prefixes) if prefixes else []
    else:
        paths = [p for pre in prefixes for p in store.list(pre) if p.endswith(".parquet")]
        frames = [read_parquet(store, p) for p in sorted(set(paths))]
    frames = [f for f in frames if f is not None and not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, compression="zstd")
    return buf.getvalue()


class LocalStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.uri = f"local:{self.root}"

    def read_bytes(self, path: str) -> bytes | None:
        p = self.root / path
        return p.read_bytes() if p.is_file() else None

    def list(self, prefix: str) -> list[str]:
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(p.relative_to(self.root).as_posix() for p in base.rglob("*") if p.is_file())

    def commit(self, files: dict[str, bytes], message: str) -> None:
        # Write every file to a temp name first, then rename: a crash never leaves a new
        # revision file without its matching state file (or the reverse) half-written.
        staged: list[tuple[Path, Path]] = []
        for rel, data in files.items():
            dest = self.root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(data)
            staged.append((tmp, dest))
        for tmp, dest in staged:
            tmp.replace(dest)


class HubStore:
    """HF Hub dataset repo. One ``create_commit`` per call, so a run is atomic."""

    def __init__(self, repo_id: str, token: str | None = None) -> None:
        from huggingface_hub import HfApi

        self.repo_id = repo_id
        self.uri = f"hf:{repo_id}"
        self.api = HfApi(token=token or os.environ.get("HF_TOKEN") or None)  # "" means anonymous

    def read_bytes(self, path: str) -> bytes | None:
        from huggingface_hub.utils import EntryNotFoundError

        try:
            local = self.api.hf_hub_download(
                self.repo_id, path, repo_type="dataset", force_download=True
            )
        except EntryNotFoundError:
            return None
        return Path(local).read_bytes()

    def list(self, prefix: str) -> list[str]:
        files = self.api.list_repo_files(self.repo_id, repo_type="dataset")
        return sorted(f for f in files if f.startswith(prefix))

    def read_tree(self, prefix: str) -> list[pd.DataFrame]:
        return self.read_trees([prefix])

    def read_trees(self, prefixes: list[str]) -> list[pd.DataFrame]:
        """Every Parquet file under any of ``prefixes``, in one snapshot call."""
        local = Path(
            self.api.snapshot_download(
                self.repo_id, repo_type="dataset", allow_patterns=[f"{p}*" for p in prefixes]
            )
        )
        paths = sorted({f for p in prefixes for f in (local / p).rglob("*.parquet")})
        return [pd.read_parquet(f) for f in paths]

    def commit(self, files: dict[str, bytes], message: str) -> None:
        from huggingface_hub import CommitOperationAdd

        ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=d) for p, d in files.items()]
        self.api.create_commit(
            self.repo_id, operations=ops, commit_message=message, repo_type="dataset"
        )


def open_store(uri: str) -> Store:
    scheme, _, target = uri.partition(":")
    if scheme == "local" and target:
        return LocalStore(target)
    if scheme == "hf" and target:
        return HubStore(target)
    raise ValueError(f"store URI must be 'local:<dir>' or 'hf:<owner>/<repo>', got {uri!r}")
