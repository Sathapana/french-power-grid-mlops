"""Model card: what gets promoted, exported to the HF model repo and used by the issuer.

Two kinds of card:

- ``ModelCard`` (MSTL, ADR-0007): MSTL is refit at every issue, so the artifact is the
  recipe plus the band calibration frozen at export time, not a weights file.
- ``GbmCard`` (LightGBM, ADR-0010): ``model.json`` plus one booster per quantile under
  ``lgbm/``, the reconciliation matrix and the per-region conformal corrections.

The ``production`` tag on the model repo marks the card the issuer uses; other tags (e.g.
``mstl-baseline``) keep earlier cards issuable side by side.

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
from gridcast.models.conformal import CQR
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


@dataclass(frozen=True)
class GbmCard:
    model: str
    version: str
    kind: str
    features: list
    regions: list  # hierarchy order: France first, then the 12 regions
    quantiles: list
    num_boost_round: int
    params: dict
    train_start: str
    train_end: str
    reconcile: str
    projection: list  # P, 12 x 13: bottom-level reconciled q50 = P @ base q50
    cqr: dict  # region -> [c_lo, c_hi, n]
    calib_window: str
    backtest: dict
    created_at_utc: str
    # ADR-0013: online band tracking at issue time (eta, lag_days, tail); None = frozen CQR.
    tracking: dict | None = None
    root: str = ""  # local folder holding model.json and lgbm/; not serialized

    BOOSTER_DIR = "lgbm"

    def forecaster(self):
        if not self.root:
            raise ValueError("LightGBM boosters not loaded; call load_card(..., load_weights=True)")
        from gridcast.models.gbm import QuantileGBM

        return QuantileGBM.load(Path(self.root) / self.BOOSTER_DIR, self.quantiles)

    def corrections(self) -> dict[str, CQR]:
        return {r: CQR(float(v[0]), float(v[1]), int(v[2])) for r, v in self.cqr.items()}

    def band_tracking(self):
        from gridcast.models.conformal import BandTracking

        return BandTracking(**self.tracking) if self.tracking else None

    def booster_files(self) -> list[str]:
        from gridcast.models.gbm import QuantileGBM

        return [f"{self.BOOSTER_DIR}/{QuantileGBM.file_name(q)}" for q in self.quantiles]

    def to_json(self) -> str:
        d = asdict(self)
        d.pop("root")
        return json.dumps(d, indent=2, default=str)


def card_from_json(text: str, root: str = ""):
    d = json.loads(text)
    if d.get("kind") == "lgbm":
        return GbmCard(**d, root=root)
    return ModelCard(**d)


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


def gbm_readme(card: GbmCard) -> str:
    b = card.backtest
    return f"""---
tags: [time-series, forecasting, electricity, france, lightgbm, quantile-regression]
license: mit
---
# gridcast day-ahead load model: LightGBM, France + 12 regions

Production card for the [french-power-grid-mlops](https://github.com/Sathapana/french-power-grid-mlops)
forecaster. Version `{card.version}`.

One LightGBM booster per quantile (q05/q50/q95) for all 13 series, trained on
{card.train_start}..{card.train_end} on the scale-free target (load / mean of days D-9..D-2).
France and the regions are made coherent ({card.reconcile.upper()} reconciliation) and the
90% band is conformalized per region (CQR, window {card.calib_window}).

| Backtest, France ({b["track"]} load track, weather: {b["weather"]}) | Value |
|---|---|
| Period | {b["start"]} .. {b["end"]} ({b["n_days"]} days) |
| MAE | {b["mae_mw"]:.0f} MW (RTE day-ahead: {b["rte_d1_mae_mw"]:.0f} MW) |
| MAPE | {b["mape_pct"]:.2f}% |
| Mean pinball (q05/q50/q95) | {b["pinball_mw"]:.0f} MW |
| 90% band coverage | {b["coverage90"]:.1%} |

Files: `model.json` (card, reconciliation matrix, conformal corrections) and
`lgbm/q05.txt`, `lgbm/q50.txt`, `lgbm/q95.txt` (LightGBM text models).

Weather: Météo-France observations (Etalab 2.0) and Open-Meteo forecasts (CC BY 4.0).
"""


def export_card(
    card,
    repo_id: str,
    token: str | None = None,
    keep_previous_as: str | None = None,
    tag: str | None = None,
) -> str:
    """Push the card (and its booster files) in one commit and move ``tag`` to it.

    ``tag`` defaults to ``production``; ``challenger`` puts a card on the shadow track
    (ADR-0015) without touching production.

    ``keep_previous_as``: tag the commit ``production`` pointed to before, so the previous
    card stays loadable as ``hf:<repo>@<tag>`` (an existing tag of that name is kept).
    """
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token or os.environ.get("HF_TOKEN") or None)  # "" means anonymous
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    ops = [CommitOperationAdd("model.json", card.to_json().encode())]
    if isinstance(card, GbmCard):
        ops.append(CommitOperationAdd("README.md", gbm_readme(card).encode()))
        ops += [CommitOperationAdd(f, str(Path(card.root) / f)) for f in card.booster_files()]
        ref = Path(card.root) / "reference.parquet"  # ADR-0015: drift reference
        if ref.exists():
            ops.append(CommitOperationAdd("reference.parquet", str(ref)))
    else:
        ops.append(CommitOperationAdd("README.md", readme(card).encode()))
    refs = api.list_repo_refs(repo_id, repo_type="model")
    tags = {t.name: t.target_commit for t in refs.tags}
    prev_prod = tags.get(PRODUCTION_TAG)
    prev_tag = keep_previous_as
    if prev_tag == "auto" and prev_prod:
        prev_tag = f"prev-{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%SZ}"
    if prev_tag and prev_prod and prev_tag not in tags:
        api.create_tag(repo_id, tag=prev_tag, revision=prev_prod, repo_type="model")
    tag = tag or PRODUCTION_TAG
    prev_oid = tags.get(tag)
    info = api.create_commit(
        repo_id, repo_type="model", operations=ops, commit_message=f"{tag}: {card.version}"
    )
    if prev_oid:
        api.delete_tag(repo_id, tag=tag, repo_type="model")
        try:
            api.create_tag(repo_id, tag=tag, revision=info.oid, repo_type="model")
        except Exception:
            api.create_tag(repo_id, tag=tag, revision=prev_oid, repo_type="model")
            raise
    else:
        api.create_tag(repo_id, tag=tag, revision=info.oid, repo_type="model")
    return info.oid


def verify_card(
    source: str,
    *,
    max_mae_ratio_vs_rte: float = 1.0,
    coverage_band: tuple[float, float] = (0.87, 0.93),
) -> dict:
    """Validate a candidate model card (schema, weights, backtest gates, and smoke replays)."""
    card = load_card(source, load_weights=True)
    errors: list[str] = []
    checks: dict[str, object] = {"version": card.version}

    bt = card.backtest or {}
    cov = bt.get("coverage90")
    if cov is None:
        errors.append("backtest missing coverage90")
    elif not (coverage_band[0] <= float(cov) <= coverage_band[1]):
        errors.append(f"coverage90 {cov:.3f} outside {coverage_band}")
    checks["coverage90"] = cov

    if isinstance(card, GbmCard):
        checks["kind"] = "lgbm"
        mae = bt.get("mae_mw")
        rte_mae = bt.get("rte_d1_mae_mw")
        if mae is None or not rte_mae:
            errors.append("backtest missing mae_mw or rte_d1_mae_mw")
        else:
            ratio = float(mae) / float(rte_mae)
            checks["mae_ratio_vs_rte"] = round(ratio, 4)
            if ratio > max_mae_ratio_vs_rte:
                errors.append(f"MAE ratio vs RTE {ratio:.3f} > {max_mae_ratio_vs_rte}")
        for rel in card.booster_files():
            if not (Path(card.root) / rel).is_file():
                errors.append(f"missing booster file: {rel}")
        proj = np.asarray(card.projection, dtype=float)
        expected_shape = (len(card.regions) - 1, len(card.regions))
        if proj.shape != expected_shape:
            errors.append(f"projection shape {proj.shape} != {expected_shape}")
        missing_cqr = [r for r in card.regions if r not in card.cqr]
        if missing_cqr:
            errors.append(f"missing CQR regions: {missing_cqr}")
        if not errors:
            forecaster = card.forecaster()
            for q, booster in forecaster.boosters.items():
                if list(booster.feature_name()) != list(card.features):
                    errors.append(f"booster q{round(q * 100):02d} features mismatch card.features")
        if not errors:
            from gridcast.eval.golden import replay_gbm_smoke

            replays = replay_gbm_smoke(card)
            checks["smoke_replays"] = {r.key: r.passed for r in replays}
            for r in replays:
                if not r.passed:
                    errors.append(f"smoke replay {r.key} failed: {r.reasons}")
    else:
        checks["kind"] = "mstl"

    return {"version": card.version, "passed": not errors, "checks": checks, "errors": errors}


def card_version(source: str) -> str:
    """Only the version of a card (model.json alone: no booster download)."""
    if source.startswith("hf:"):
        from huggingface_hub import hf_hub_download

        repo, _, rev = source[3:].partition("@")
        path = hf_hub_download(
            repo, "model.json", repo_type="model", revision=rev or PRODUCTION_TAG
        )
        return json.loads(Path(path).read_text())["version"]
    return json.loads(Path(source).read_text())["version"]


def load_card(source: str, reference: bool = False, *, load_weights: bool = True):
    """A ``ModelCard`` or ``GbmCard`` from a model.json path or ``hf:<repo>[@<rev>]``.

    For a LightGBM card, ``load_weights=True`` also downloads the booster files next to
    model.json (and the drift reference when ``reference=True``); pass ``load_weights=False``
    for metadata-only callers (e.g. serving API).
    """
    if source.startswith("hf:"):
        from huggingface_hub import hf_hub_download, snapshot_download

        repo, _, rev = source[3:].partition("@")
        rev = rev or PRODUCTION_TAG
        path = Path(hf_hub_download(repo, "model.json", repo_type="model", revision=rev))
        text = path.read_text()
        if load_weights and json.loads(text).get("kind") == "lgbm":
            root = snapshot_download(
                repo,
                repo_type="model",
                revision=rev,
                allow_patterns=["model.json", "lgbm/*"]
                + (["reference.parquet"] if reference else []),
            )
            return card_from_json(text, root=root)
        return card_from_json(text)
    path = Path(source)
    return card_from_json(path.read_text(), root=str(path.parent) if load_weights else "")
