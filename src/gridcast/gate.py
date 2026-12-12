"""Promotion gate on the live shadow track (ADR-0015).

A challenger card is first exported under the ``challenger`` tag, and the daily issuer
issues it next to production: the shadow track. Promotion is a commit of the card to
``models/production/``; before ``promote.yml`` moves the ``production`` tag, the gate
compares the two versions on what both issued:

- **Same days only:** target dates both versions issued, every slot of which has an actual
  as known now, and the series both forecast. A model is never judged on a day the other
  did not face.
- **Rules:** at least ``MIN_DAYS`` such days; mean pinball loss (q05, q50, q95) lower than
  the champion's; 90% coverage inside ``BAND``. These are the backtest's champion rule
  (ADR-0010), now on the live track.
- **Not a new model:** a card whose version equals production's (a metadata edit, such as
  enabling band tracking) passes without a track.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from gridcast.eval.metrics import coverage, mean_pinball
from gridcast.issue import REGIONAL_REVISIONS, REVISIONS, issued_history
from gridcast.live_features import as_of_load
from gridcast.store import Store, read_parquet_tree
from gridcast.timegrid import PARIS

MIN_DAYS = 28
BAND = (0.87, 0.93)
LOOKBACK_DAYS = 120


def shadow_track(
    store: Store, versions: list[str], now: pd.Timestamp, days: int = LOOKBACK_DAYS
) -> pd.DataFrame:
    """Issued rows of ``versions`` joined to the actuals known at ``now`` (complete days)."""
    last = now.tz_convert(PARIS).date() - timedelta(days=1)
    frames = [f for f in (issued_history(store, v, last, days) for v in versions) if not f.empty]
    if not frames:
        return pd.DataFrame()
    fc = pd.concat(frames, ignore_index=True)
    revisions = pd.concat(
        [read_parquet_tree(store, REVISIONS), read_parquet_tree(store, REGIONAL_REVISIONS)],
        ignore_index=True,
    )
    actual = as_of_load(revisions, now).rename(columns={"consumption_mw": "y"})
    out = fc.merge(actual, on=["region_code", "ts_utc"], how="left")
    complete = out.groupby(["model_version", "region_code", "target_date"])["y"].transform(
        lambda s: s.notna().all()
    )
    return out[complete].reset_index(drop=True)


def common_rows(track: pd.DataFrame, challenger: str, champion: str) -> pd.DataFrame:
    """Rows of both versions on the (series, slot) pairs both issued and can be scored."""
    key = ["region_code", "ts_utc"]
    a = track[track["model_version"] == challenger]
    b = track[track["model_version"] == champion]
    both = a[key].merge(b[key], on=key)
    return track[track["model_version"].isin([challenger, champion])].merge(both, on=key)


def scores(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for version, g in rows.groupby("model_version"):
        out.append(
            {
                "model_version": version,
                "days": g["target_date"].nunique(),
                "series": g["region_code"].nunique(),
                "slots": len(g),
                "pinball_mw": mean_pinball(g["y"], g["q05"], g["q50"], g["q95"]),
                "mae_mw": float((g["y"] - g["q50"]).abs().mean()),
                "coverage90": coverage(g["y"], g["q05"], g["q95"]),
            }
        )
    return pd.DataFrame(out)


def decide(track: pd.DataFrame, challenger: str, champion: str, min_days: int = MIN_DAYS) -> dict:
    if challenger == champion:
        return {"passed": True, "reasons": ["same version as production: nothing to compare"]}
    rows = common_rows(track, challenger, champion) if not track.empty else track
    s = scores(rows).set_index("model_version") if len(rows) else pd.DataFrame()
    days = int(s["days"].min()) if len(s) == 2 else 0
    reasons = []
    if days < min_days:
        reasons.append(f"{days} shadow days in common, {min_days} needed")
    if len(s) == 2:
        c, p = s.loc[challenger], s.loc[champion]
        if not c["pinball_mw"] < p["pinball_mw"]:
            reasons.append(
                f"pinball {c['pinball_mw']:.1f} MW is not below production's {p['pinball_mw']:.1f}"
            )
        if not BAND[0] <= c["coverage90"] <= BAND[1]:
            reasons.append(f"coverage {c['coverage90']:.3f} outside {BAND[0]}-{BAND[1]}")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "challenger": challenger,
        "champion": champion,
        "common_days": days,
        "scores": s.reset_index().to_dict("records") if len(s) else [],
    }
