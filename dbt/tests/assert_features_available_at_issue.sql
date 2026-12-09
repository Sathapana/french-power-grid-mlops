{#-
  Every lag/rolling input of a row must be at least 1 h older than the row's issue time
  (tr publishes about an hour behind real time). Structural guard against anyone adding a 24 h
  lag or widening the rolling window later.
-#}
select region_code, ts_utc, issue_at_utc
from {{ ref('mart_grid_features') }}
where ts_utc - interval '48 hours' > issue_at_utc - interval '1 hour'
