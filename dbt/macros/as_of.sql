{#-
  as_of(relation, t0): the grid exactly as it was known at t0.

  For every (region_code, ts_utc) key, return the single vintage with the latest
  known_from_utc <= t0 (ties broken by vintage_rank: definitive > consolidated > tr).
  Nothing published after t0 can leak through: that is the whole point of the
  revision log (ADR-0001) and the honest evaluation track (ADR-0004).

  `relation` must expose region_code, ts_utc, known_from_utc and vintage_rank
  (int_grid_vintages does). `t0` is any SQL expression yielding a timestamptz.
  Window functions keep this ANSI-portable (no DISTINCT ON).
-#}
{% macro as_of(relation, t0) -%}
select *
from (
    select
        v.*,
        row_number() over (
            partition by v.region_code, v.ts_utc
            order by v.known_from_utc desc, v.vintage_rank desc
        ) as as_of_rank
    from {{ relation }} as v
    where v.known_from_utc <= ({{ t0 }})
) as as_of_vintages
where as_of_rank = 1
{%- endmacro %}


{#- Paris civil timestamp (timestamp without time zone) for a timestamptz expression. -#}
{% macro to_paris(ts) -%}
(({{ ts }}) at time zone 'Europe/Paris')
{%- endmacro %}


{#- Issue time of the day-ahead forecast covering Paris date `d`: D-1 12:00 Europe/Paris. -#}
{% macro issue_at_utc(d) -%}
((({{ d }}) - 1 + time '12:00') at time zone 'Europe/Paris')
{%- endmacro %}
