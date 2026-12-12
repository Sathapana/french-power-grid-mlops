{{
    config(
        materialized='incremental',
        incremental_strategy='delete+insert',
        unique_key=['region_code', 'ts_utc', 'source_vintage', 'known_from_utc'],
        post_hook=[
            "create index if not exists {{ this.name }}_key_known_idx on {{ this }} (region_code, ts_utc, known_from_utc desc)",
            "create index if not exists {{ this.name }}_known_from_idx on {{ this }} (known_from_utc)",
            "create index if not exists {{ this.name }}_loaded_at_idx on {{ this }} (loaded_at_utc)",
            "analyze {{ this }}",
        ]
    )
}}
{#-
  Every known version of every 30-min grid value: provisional tr revisions from our
  collector plus consolidated/definitive history. This is the relation as_of() reads.
  vintage_rank orders maturity: tr (1) < consolidated (2) < definitive (3).
-#}
with vintages as (
    select * from {{ ref('stg_odre__tr_revisions') }}
    {% if is_incremental() %}
    where known_from_utc >= (
        select coalesce(max(known_from_utc), '1900-01-01'::timestamptz) - interval '7 days'
        from {{ this }}
        where source_vintage = 'tr'
    )
    {% endif %}
    union all
    select * from {{ ref('stg_odre__cons_def') }}
    {% if is_incremental() %}
    -- One whole batch per reload: take it only when it is newer than the last one built.
    -- (A "- 1 hour" margin re-inserted all ~3 M rows on every run within the hour.)
    where loaded_at_utc > (
        select coalesce(max(loaded_at_utc), '1900-01-01'::timestamptz)
        from {{ this }}
        where source_vintage != 'tr'
    )
    {% endif %}
)

select
    *,
    case source_vintage when 'tr' then 1 when 'consolidated' then 2 else 3 end as vintage_rank
from vintages
