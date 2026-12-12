"""Archive stores: a local directory or a Hugging Face Hub dataset repo.

Both expose the same tiny API so the collector, the GitHub Actions lane and the local
Prefect stack run identical code. URIs: ``local:<dir>`` or ``hf:<owner>/<repo>``.
"""

from __future__ import annotations

import io
import os
import re
import uuid
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Protocol

import pandas as pd

_PARTITION_DATE = re.compile(r"(?:^|/)date=(\d{4}-\d{2}-\d{2})(?:/|$)")


def _partition_date(path: str) -> date | None:
    m = _PARTITION_DATE.search(path)
    return date.fromisoformat(m.group(1)) if m else None


class Store(Protocol):
    uri: str

    def read_bytes(self, path: str) -> bytes | None: ...

    def list(self, prefix: str) -> list[str]: ...

    def commit(
        self, files: dict[str, bytes], message: str, delete: list[str] | None = None
    ) -> None: ...


def read_parquet(store: Store, path: str) -> pd.DataFrame | None:
    data = store.read_bytes(path)
    return None if data is None else pd.read_parquet(io.BytesIO(data))


def read_parquet_tree(store: Store, prefix: str, *, since_date: date | None = None) -> pd.DataFrame:
    """Concatenate every Parquet file under ``prefix`` (empty frame if none).

    The Hub store fetches the matching subtree in one snapshot call instead of one download
    per file. When ``since_date`` is given, ISO ``date=YYYY-MM-DD`` partitions older than
    ``since_date`` are skipped (non-ISO partitions such as fixture names are kept).
    """
    if isinstance(store, HubStore):
        frames = store.read_tree(prefix, since_date=since_date)
    else:
        paths = [
            p
            for p in store.list(prefix)
            if p.endswith(".parquet")
            and (since_date is None or (d := _partition_date(p)) is None or d >= since_date)
        ]
        frames = [read_parquet(store, p) for p in paths]
    frames = [f for f in frames if f is not None and not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def read_parquet_trees(
    store: Store, prefixes: list[str], *, since_date: date | None = None
) -> pd.DataFrame:
    """``read_parquet_tree`` over several prefixes (one Hub snapshot call)."""
    if isinstance(store, HubStore):
        frames = store.read_trees(prefixes, since_date=since_date) if prefixes else []
    else:
        paths = [
            p
            for pre in prefixes
            for p in store.list(pre)
            if p.endswith(".parquet")
            and (since_date is None or (d := _partition_date(p)) is None or d >= since_date)
        ]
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

    def commit(
        self, files: dict[str, bytes], message: str, delete: list[str] | None = None
    ) -> None:
        # Write every file to a temp name first, then rename: a crash never leaves a new
        # revision file without its matching state file (or the reverse) half-written.
        staged: list[tuple[Path, Path]] = []
        for rel, data in files.items():
            dest = self.root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f"{dest.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_bytes(data)
            staged.append((tmp, dest))
        for tmp, dest in staged:
            tmp.replace(dest)
        for rel in delete or ():
            target = self.root / rel
            if target.is_file():
                target.unlink()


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

    def read_tree(self, prefix: str, *, since_date: date | None = None) -> list[pd.DataFrame]:
        return self.read_trees([prefix], since_date=since_date)

    def read_trees(
        self, prefixes: list[str], *, since_date: date | None = None
    ) -> list[pd.DataFrame]:
        """Every Parquet file under any of ``prefixes``, in one snapshot call."""
        if not prefixes:
            return []
        if since_date is None:
            patterns = [f"{p}*" for p in prefixes]
        else:
            end_date = datetime.now(UTC).date() + timedelta(days=2)
            span = (end_date - since_date).days
            if 0 <= span <= 180:
                patterns = [
                    f"{p}date={since_date + timedelta(days=k):%Y-%m-%d}/*"
                    for p in prefixes
                    for k in range(span + 1)
                ]
            else:
                patterns = [
                    path
                    for p in prefixes
                    for path in self.list(p)
                    if path.endswith(".parquet")
                    and ((d := _partition_date(path)) is None or d >= since_date)
                ]
                if not patterns:
                    return []
        local = Path(
            self.api.snapshot_download(self.repo_id, repo_type="dataset", allow_patterns=patterns)
        )
        paths = sorted(
            {f for p in prefixes if (local / p).exists() for f in (local / p).rglob("*.parquet")}
        )
        if since_date is not None:
            paths = [
                f
                for f in paths
                if (d := _partition_date(f.relative_to(local).as_posix())) is None
                or d >= since_date
            ]
        return [pd.read_parquet(f) for f in paths]

    def commit(
        self, files: dict[str, bytes], message: str, delete: list[str] | None = None
    ) -> None:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        ops: list = [
            CommitOperationAdd(path_in_repo=p, path_or_fileobj=d) for p, d in files.items()
        ]
        ops += [CommitOperationDelete(path_in_repo=p) for p in (delete or ())]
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
