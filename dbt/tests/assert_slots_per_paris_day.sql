{#-
  Every complete Paris day has exactly the half-hours eCO2mix publishes: 48, 46 on spring
  DST days, and 48 (not 50) on autumn DST days, because every dataset leaves out the first
  02:00 hour (ADR-0002). Verified gaps in the known_data_gaps seed are honoured. A region's
  first and last days with data are partial and skipped.
-#}
with days as (
    select
        region_code,
        paris_date,
        count(consumption_mw)                                       as filled
    from {{ ref('int_grid_latest') }}
    where consumption_mw is not null
    group by 1, 2
),

bounds as (
    select region_code, min(paris_date) as first_day, max(paris_date) as last_day
    from days group by 1
)

select
    d.region_code,
    d.paris_date,
    d.filled,
    coalesce(g.expected_filled_slots,
             c.expected_slots_published)
                                                                    as expected
from days as d
inner join bounds as b on b.region_code = d.region_code
inner join {{ ref('stg_reference__calendar') }} as c on c.paris_date = d.paris_date
left join {{ ref('known_data_gaps') }} as g
    on g.paris_date = d.paris_date and g.region_code in (d.region_code, '*')
where d.paris_date > b.first_day
  and d.paris_date < b.last_day
  and d.filled <> coalesce(g.expected_filled_slots,
             c.expected_slots_published)
