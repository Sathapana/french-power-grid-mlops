"""Model card: what gets promoted, exported to the HF model repo and used by the issuer.

MSTL is refit at every issue, so the deployable artifact is the recipe (model name and
parameters) plus the band calibration frozen at export time, not a weights file
(ADR-0007). The ``production`` tag on the model repo marks the card the issuer uses.

Sources: a local path to ``model.json``, or ``hf:<owner>/<repo>[@<revision>]`` (default
revision: ``production``).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast.models import build
from gridcast.models.intervals import RelativeBand, fit_band

PRODUCTION_TAG = "production"


@dataclass(frozen=True)
class ModelCard:
    model: str
    params: dict
    version: str
    band_lo: float
    band_hi: float
    band_n: int
    band_window: str
    backtest: dict
    created_at_utc: str

    def forecaster(self):
        return build(self.model, **self.params)

    def band(self) -> RelativeBand:
        return RelativeBand(self.band_lo, self.band_hi, self.band_n)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    @classmethod
    def from_json(cls, text: str) -> ModelCard:
        return cls(**json.loads(text))


def card_from_backtest(backtest_dir: Path, model: str | None = None) -> ModelCard:
    """Card for the backtest champion (or ``model``), band from its last 28 days."""
    summary = json.loads((backtest_dir / "summary.json").read_text())
    name = model or summary["champion"]
    pts = pd.read_parquet(backtest_dir / "points.parquet")
    pts = pts[pts["model"] == name]
    window = summary["config"]["window_days"]
    last = pts["target_date"].max()
    cal = pts[pts["target_date"] > last - pd.Timedelta(days=window)]
    band = fit_band(cal["y"].to_numpy(), cal["q50"].to_numpy())
    if band is None:
        raise ValueError(f"not enough backtest points to calibrate {name}")
    m = summary["metrics"][name]
    return ModelCard(
        model=name,
        params=summary["params"].get(name, {}),
        version=f"{name}-{summary['backtest_id']}",
        band_lo=band.lo,
        band_hi=band.hi,
        band_n=band.n,
        band_window=f"{cal['target_date'].min():%Y-%m-%d}..{last:%Y-%m-%d}",
        backtest={
            "id": summary["backtest_id"],
            "start": summary["config"]["start"],
            "end": summary["config"]["end"],
            "track": summary["config"]["track"],
            "weather": summary["config"]["weather"],
            **{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in m.items()},
            "rte_d1_mae_mw": summary["metrics"]["rte_d1"]["mae_mw"],
        },
        created_at_utc=pd.Timestamp.now(tz="UTC").isoformat(),
    )


def readme(card: ModelCard) -> str:
    b = card.backtest
    return f"""---
tags: [time-series, forecasting, electricity, france]
license: mit
---
# gridcast day-ahead national load model

Production card for the [french-power-grid-mlops](https://github.com/Sathapana/french-power-grid-mlops)
forecaster. Version `{card.version}`: model `{card.model}` with params `{card.params}`.

MSTL is refit at every issue (D-1 12:00 Europe/Paris) on the trailing weeks of RTE
eCO2mix data, so this repo holds the recipe and the band calibration (`model.json`),
not a weights file.

| Backtest ({b["track"]} track, weather: {b["weather"]}) | Value |
|---|---|
| Period | {b["start"]} .. {b["end"]} ({b["n_days"]} days) |
| MAE | {b["mae_mw"]:.0f} MW (RTE day-ahead: {b["rte_d1_mae_mw"]:.0f} MW) |
| MAPE | {b["mape_pct"]:.2f}% |
| Mean pinball (q05/q50/q95) | {b["pinball_mw"]:.0f} MW |
| 90% band coverage | {b["coverage90"]:.1%} |

Band: relative error quantiles [{card.band_lo:+.2%}, {card.band_hi:+.2%}] fitted on
{card.band_window} ({card.band_n} slots).

The historical track uses consolidated data up to the issue time, so it is optimistic;
the honest live-shadow track is scored from issued forecasts.
"""


def export_card(card: ModelCard, repo_id: str, token: str | None = None) -> str:
    """Push model.json + README.md in one commit and move the ``production`` tag to it."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token or os.environ.get("HF_TOKEN") or None)  # "" means anonymous
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    info = api.create_commit(
        repo_id,
        repo_type="model",
        operations=[
            CommitOperationAdd("model.json", card.to_json().encode()),
            CommitOperationAdd("README.md", readme(card).encode()),
        ],
        commit_message=f"promote {card.version}",
    )
    refs = api.list_repo_refs(repo_id, repo_type="model")
    if any(t.name == PRODUCTION_TAG for t in refs.tags):
        api.delete_tag(repo_id, tag=PRODUCTION_TAG, repo_type="model")
    api.create_tag(repo_id, tag=PRODUCTION_TAG, revision=info.oid, repo_type="model")
    return info.oid


def load_card(source: str) -> ModelCard:
    if source.startswith("hf:"):
        from huggingface_hub import hf_hub_download

        repo, _, rev = source[3:].partition("@")
        path = hf_hub_download(
            repo, "model.json", repo_type="model", revision=rev or PRODUCTION_TAG
        )
        return ModelCard.from_json(Path(path).read_text())
    return ModelCard.from_json(Path(source).read_text())
