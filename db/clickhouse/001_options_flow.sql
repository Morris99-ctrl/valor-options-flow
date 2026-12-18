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

-- Provider option-chain observations are snapshots, never execution prints.
-- ReplacingMergeTree uses snapshot identity as its sorting key. Reads that
-- require immediate duplicate collapse should use FINAL until background merges.
CREATE TABLE IF NOT EXISTS opra_flow.option_chain_snapshots
(
    snapshot_id             String,
    ticker                  LowCardinality(String),
    provider                LowCardinality(String),
    record_type             LowCardinality(String),
    source_timestamp_ms     Nullable(UInt64),
    received_timestamp_ms   UInt64,
    is_synthetic            UInt8,
    contract_count          UInt32,
    payload_sha256          FixedString(64),
    metadata_json           String
)
ENGINE = ReplacingMergeTree(received_timestamp_ms)
PARTITION BY cityHash64(snapshot_id) % 64
ORDER BY snapshot_id;

CREATE TABLE IF NOT EXISTS opra_flow.option_chain_contracts
(
    snapshot_id                 String,
    contract_index              UInt32,
    ticker                      LowCardinality(String),
    provider                    LowCardinality(String),
    received_timestamp_ms       UInt64,
    contract_id                 String,
    contract_symbol             Nullable(String),
    expiry                      String,
    dte                         Nullable(UInt16),
    strike                      Float64,
    cp                          Enum8('CALL' = 1, 'PUT' = 2, 'C' = 3, 'P' = 4),
    last_trade_timestamp_ms     Nullable(UInt64),
    last_price                  Nullable(Float64),
    bid                         Nullable(Float64),
    ask                         Nullable(Float64),
    change                      Nullable(Float64),
    percent_change              Nullable(Float64),
    volume                      Nullable(UInt64),
    open_interest               Nullable(UInt64),
    implied_volatility          Nullable(Float64),
    in_the_money                Nullable(UInt8),
    contract_size_json          Nullable(String),
    currency                    Nullable(String),
    quality_flags               Array(String),
    raw_payload_json            Nullable(String),
    contract_json               String
)
ENGINE = ReplacingMergeTree(received_timestamp_ms)
PARTITION BY cityHash64(snapshot_id) % 64
ORDER BY (snapshot_id, contract_id);
 
 -- Provider-sourced daily OHLC history for realized-volatility research.
 CREATE TABLE IF NOT EXISTS opra_flow.market_price_bars
 (
     provider                LowCardinality(String),
     ticker                  LowCardinality(String),
     interval                LowCardinality(String),
     timestamp_ms            UInt64,
     received_timestamp_ms   UInt64,
     open                    Float64,
     high                    Float64,
     low                     Float64,
     close                   Float64,
     volume                  Nullable(UInt64),
     adjustment_basis        LowCardinality(String),
     metadata_json           String
 )
 ENGINE = ReplacingMergeTree(received_timestamp_ms)
 PARTITION BY toYYYYMM(fromUnixTimestamp64Milli(timestamp_ms))
 ORDER BY (provider, ticker, interval, timestamp_ms);
 