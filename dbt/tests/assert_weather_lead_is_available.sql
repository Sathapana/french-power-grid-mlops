{#-
  The lead a slot needs, counted from the 00 UTC run of D-1, must lie in [22 h, 48 h): the run
  is out by about 07 UTC, before the 10:00/11:00 UTC issue, and d2 (48 h) can still serve it.
  A change to the issue time or the grid that breaks this fails here, not silently in a backtest.
-#}
select region_code, ts_utc, needed_lead_h
from {{ ref('int_weather_features') }}
where needed_lead_h < 22 or needed_lead_h >= 48
