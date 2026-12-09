{{
    config(
        post_hook=[
            "create index if not exists {{ this.name }}_key_known_idx on {{ this }} (region_code, ts_utc, known_from_utc desc)",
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
    union all
    select * from {{ ref('stg_odre__cons_def') }}
)

select
    *,
    case source_vintage when 'tr' then 1 when 'consolidated' then 2 else 3 end as vintage_rank
from vintages
