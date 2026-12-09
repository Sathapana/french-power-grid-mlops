{#-
  Unit test of the as_of() macro on a hand-built vintage history for one slot:
    v1 tr       known 01:00  -> 100
    v2 tr       known 05:00  -> 110   (provisional revision)
    v3 consol.  known May    -> 120   (consolidation)
  as_of must return nothing before v1, then the latest version known at t0.
  Any returned row is a failure.
-#}
{% set history %}
(select * from (values
    ('FR', timestamptz '2026-01-01 00:00+00', timestamptz '2026-01-01 01:00+00', 1, 100.0),
    ('FR', timestamptz '2026-01-01 00:00+00', timestamptz '2026-01-01 05:00+00', 1, 110.0),
    ('FR', timestamptz '2026-01-01 00:00+00', timestamptz '2026-05-01 00:00+00', 2, 120.0)
) as h(region_code, ts_utc, known_from_utc, vintage_rank, consumption_mw))
{% endset %}

with expectations as (
    select * from (values
        (timestamptz '2026-01-01 00:30+00', null::double precision),
        (timestamptz '2026-01-01 01:00+00', 100.0),
        (timestamptz '2026-01-01 03:00+00', 100.0),
        (timestamptz '2026-01-01 06:00+00', 110.0),
        (timestamptz '2026-06-01 00:00+00', 120.0)
    ) as e(t0, expected_mw)
),

observed as (
    {% for t0 in ["2026-01-01 00:30+00", "2026-01-01 01:00+00", "2026-01-01 03:00+00",
                  "2026-01-01 06:00+00", "2026-06-01 00:00+00"] %}
    select timestamptz '{{ t0 }}' as t0, max(consumption_mw) as got_mw, count(*) as n
    from ({{ as_of(history, "timestamptz '" ~ t0 ~ "'") }}) as a
    {% if not loop.last %}union all{% endif %}
    {% endfor %}
)

select e.t0, e.expected_mw, o.got_mw, o.n
from expectations as e
inner join observed as o on o.t0 = e.t0
where o.n > 1
   or (e.expected_mw is null and o.n <> 0)
   or (e.expected_mw is not null and o.got_mw is distinct from e.expected_mw)
