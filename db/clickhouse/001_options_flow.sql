CREATE DATABASE IF NOT EXISTS opra_flow;

CREATE TABLE IF NOT EXISTS opra_flow.enriched_options_flow
(
    flow_id         UUID,
    ts              DateTime64(3, 'UTC'),
    ticker          LowCardinality(String),
    sector          LowCardinality(String),
    contract_id     String,
    expiry          Date,
    dte             UInt16,
    strike          Float64,
    cp              Enum8('CALL' = 1, 'PUT' = 2),
    spot            Float64,
    bid             Float64,
    ask             Float64,
    price           Float64,
    size            UInt32,
    premium         Float64,
    side            Enum8('ASK' = 1, 'BID' = 2, 'MID' = 3),
    trade_type      Enum8('SWEEP' = 1, 'BLOCK' = 2, 'SPLIT' = 3, 'MULTI' = 4, 'STD' = 5),
    intent          Enum8('OPEN' = 1, 'CLOSE' = 2, 'UNKNOWN' = 3),
    sentiment       Enum8('BULL' = 1, 'BEAR' = 2, 'NEUT' = 3),
    exchange        LowCardinality(String),
    day_volume      UInt32,
    open_interest   UInt32,
    vol_oi_ratio    Float32,
    unusual_score   UInt8,
    fill_count      UInt16 DEFAULT 1
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (ticker, ts, contract_id)
TTL ts + INTERVAL 365 DAY;

-- 1-minute aggregated net premium flow for fast ticker/sector charts
CREATE MATERIALIZED VIEW IF NOT EXISTS opra_flow.net_flow_1m
ENGINE = SummingMergeTree
PARTITION BY toYYYYMM(bucket)
ORDER BY (ticker, sector, bucket)
AS SELECT
    toStartOfMinute(ts) AS bucket,
    ticker,
    sector,
    sumIf(premium, cp = 'CALL') AS call_premium,
    sumIf(premium, cp = 'PUT') AS put_premium,
    sumIf(premium, sentiment = 'BULL') - sumIf(premium, sentiment = 'BEAR') AS net_bull_premium,
    count() AS print_count
FROM opra_flow.enriched_options_flow
GROUP BY bucket, ticker, sector;
