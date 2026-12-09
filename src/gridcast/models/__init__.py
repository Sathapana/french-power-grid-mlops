"""Day-ahead national load forecasters.

Every forecaster has the same contract: given the local wall-clock history known before
the issue time and the local labels of the target day, return the median (q50) for each
target label. Bands come from ``intervals`` so every model is calibrated the same way.
"""

from gridcast.models.baselines import Persistence168h
from gridcast.models.mstl import MSTLForecaster

FORECASTERS = {
    Persistence168h.name: Persistence168h,
    MSTLForecaster.name: MSTLForecaster,
}


def build(name: str, **params):
    try:
        return FORECASTERS[name](**params)
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(FORECASTERS)}") from None


__all__ = ["FORECASTERS", "MSTLForecaster", "Persistence168h", "build"]
