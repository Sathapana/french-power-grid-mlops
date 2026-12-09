{#-
  One row per Paris civil date, 2012-2031: day type, holiday and DST shape.

  expected_slots: half-hours in the civil day (46 spring DST, 50 autumn DST, else 48).
  expected_slots_published: what eCO2mix actually publishes. Every dataset (tr and
  cons-def) leaves out the first 02:00-02:45 occurrence on autumn DST days, so 48 (verified
  2012-2026, ADR-0002).
-#}
with days as (
    select d::date as paris_date
    from generate_series(date '2012-01-01', date '2031-12-31', interval '1 day') as g(d)
),

shaped as (
    select
        days.paris_date,
        extract(epoch from (
            ((days.paris_date + 1)::timestamp at time zone 'Europe/Paris')
            - (days.paris_date::timestamp at time zone 'Europe/Paris')
        )) / 3600                                                   as day_hours,
        h.holiday_name
    from days
    left join {{ ref('french_public_holidays') }} as h
        on h.holiday_date = days.paris_date
)

select
    paris_date,
    extract(year from paris_date)::int                              as year,
    extract(month from paris_date)::int                             as month,
    extract(isodow from paris_date)::int                            as iso_dow,
    case
        when holiday_name is not null then 'public_holiday'
        when extract(isodow from paris_date) >= 6 then 'weekend'
        else 'weekday'
    end                                                             as day_type,
    holiday_name,
    day_hours::int                                                  as day_hours,
    case day_hours::int when 23 then 'spring' when 25 then 'autumn' end as dst_transition,
    (day_hours * 2)::int                                            as expected_slots,
    case when day_hours::int = 25 then 48 else (day_hours * 2)::int end
                                                                    as expected_slots_published
from shaped
