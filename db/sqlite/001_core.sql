PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id                  TEXT PRIMARY KEY,
    email               TEXT UNIQUE NOT NULL,
    password_hash       TEXT NOT NULL,
    subscriber_type     TEXT NOT NULL DEFAULT 'non_pro' CHECK (subscriber_type IN ('non_pro', 'pro')),
    opra_attestation_at TEXT,
    two_fa_enabled      INTEGER NOT NULL DEFAULT 0,
    stripe_customer_id  TEXT,
    plan_tier           TEXT NOT NULL DEFAULT 'free' CHECK (plan_tier IN ('free', 'active', 'pro_desk')),
    created_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS watchlists (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    is_shared   INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS watchlist_items (
    watchlist_id TEXT NOT NULL REFERENCES watchlists(id) ON DELETE CASCADE,
    ticker       TEXT NOT NULL,
    added_at     TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (watchlist_id, ticker)
);

CREATE TABLE IF NOT EXISTS saved_presets (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    filter_json TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS alert_rules (
    id                TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name              TEXT NOT NULL,
    filter_json       TEXT NOT NULL,
    channels_json     TEXT NOT NULL DEFAULT '["push"]',
    webhook_url_enc   TEXT,
    is_active         INTEGER NOT NULL DEFAULT 1,
    last_triggered_at TEXT,
    created_at        TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT REFERENCES users(id) ON DELETE SET NULL,
    action      TEXT NOT NULL,
    metadata    TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Local dev options flow table (mirrors ClickHouse enriched_options_flow for zero-Docker dev)
CREATE TABLE IF NOT EXISTS enriched_options_flow (
    flow_id       TEXT PRIMARY KEY,
    ts_ms         INTEGER NOT NULL,
    ticker        TEXT NOT NULL,
    sector        TEXT NOT NULL,
    contract_id   TEXT NOT NULL,
    expiry        TEXT NOT NULL,
    dte           INTEGER NOT NULL,
    strike        REAL NOT NULL,
    cp            TEXT NOT NULL CHECK (cp IN ('CALL', 'PUT')),
    spot          REAL NOT NULL,
    bid           REAL NOT NULL,
    ask           REAL NOT NULL,
    price         REAL NOT NULL,
    size          INTEGER NOT NULL,
    premium       REAL NOT NULL,
    side          TEXT NOT NULL CHECK (side IN ('ASK', 'BID', 'MID')),
    trade_type    TEXT NOT NULL CHECK (trade_type IN ('SWEEP', 'BLOCK', 'SPLIT', 'MULTI', 'STD')),
    intent        TEXT NOT NULL CHECK (intent IN ('OPEN', 'CLOSE', 'UNKNOWN')),
    sentiment     TEXT NOT NULL CHECK (sentiment IN ('BULL', 'BEAR', 'NEUT')),
    exchange      TEXT NOT NULL,
    day_volume    INTEGER NOT NULL,
    open_interest INTEGER NOT NULL,
    vol_oi_ratio  REAL NOT NULL,
    unusual_score INTEGER NOT NULL,
    fill_count    INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_flow_ticker_ts ON enriched_options_flow(ticker, ts_ms DESC);
CREATE INDEX IF NOT EXISTS idx_flow_prem ON enriched_options_flow(premium DESC, ts_ms DESC);
CREATE INDEX IF NOT EXISTS idx_alert_rules_active ON alert_rules(user_id) WHERE is_active = 1;

CREATE TABLE IF NOT EXISTS alert_deliveries (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_id      TEXT NOT NULL REFERENCES alert_rules(id) ON DELETE CASCADE,
    rule_name    TEXT NOT NULL,
    flow_id      TEXT NOT NULL,
    ticker       TEXT NOT NULL,
    contract_id  TEXT NOT NULL,
    premium      REAL NOT NULL,
    channel      TEXT NOT NULL,
    status       TEXT NOT NULL,
    detail       TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_alert_deliveries_ts ON alert_deliveries(id DESC);

CREATE TABLE IF NOT EXISTS journal_entries (
    id              TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    flow_id         TEXT,
    ticker          TEXT NOT NULL,
    contract_label  TEXT NOT NULL,
    direction       TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
    qty             INTEGER NOT NULL DEFAULT 1,
    entry_price     REAL NOT NULL,
    exit_price      REAL,
    status          TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'CLOSED')),
    realized_pnl    REAL NOT NULL DEFAULT 0.0,
    setup_tag       TEXT NOT NULL DEFAULT 'Flow Follow',
    notes           TEXT NOT NULL DEFAULT '',
    opened_at       TEXT NOT NULL DEFAULT (datetime('now')),
    closed_at       TEXT
);
CREATE INDEX IF NOT EXISTS idx_journal_user ON journal_entries(user_id, opened_at DESC);

CREATE TABLE IF NOT EXISTS dark_pool_prints (
    print_id    TEXT PRIMARY KEY,
    ts_ms       INTEGER NOT NULL,
    ticker      TEXT NOT NULL,
    sector      TEXT NOT NULL,
    price       REAL NOT NULL,
    size        INTEGER NOT NULL,
    notional    REAL NOT NULL,
    venue       TEXT NOT NULL,
    print_type  TEXT NOT NULL CHECK (print_type IN ('DARK_POOL', 'BLOCK', 'SWEEP')),
    side        TEXT NOT NULL CHECK (side IN ('ASK', 'BID', 'MID')),
    pct_adv     REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_dp_ticker_ts ON dark_pool_prints(ticker, ts_ms DESC);

CREATE TABLE IF NOT EXISTS saved_layouts (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    layout_json TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS gex_snapshots (
    id           TEXT PRIMARY KEY,
    ticker       TEXT NOT NULL,
    ts_ms        INTEGER NOT NULL,
    spot         REAL NOT NULL,
    net_gex      REAL NOT NULL,
    gamma_flip   REAL NOT NULL,
    call_wall    REAL NOT NULL,
    put_wall     REAL NOT NULL,
    regime       TEXT NOT NULL,
    profile_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gex_snap_ticker_ts ON gex_snapshots(ticker, ts_ms DESC);

-- Provider option-chain observations are snapshots, never execution prints.
CREATE TABLE IF NOT EXISTS option_chain_snapshots (
    snapshot_id             TEXT PRIMARY KEY,
    ticker                  TEXT NOT NULL,
    provider                TEXT NOT NULL,
    record_type             TEXT NOT NULL CHECK (record_type = 'option_chain_snapshot'),
    source_timestamp_ms     INTEGER CHECK (source_timestamp_ms IS NULL OR source_timestamp_ms >= 0),
    received_timestamp_ms   INTEGER NOT NULL CHECK (received_timestamp_ms >= 0),
    is_synthetic            INTEGER NOT NULL CHECK (is_synthetic IN (0, 1)),
    contract_count          INTEGER NOT NULL CHECK (contract_count >= 0),
    payload_sha256          TEXT NOT NULL CHECK (length(payload_sha256) = 64),
    metadata_json           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_option_chain_snapshots_ticker_received
    ON option_chain_snapshots(ticker, received_timestamp_ms DESC);

CREATE TABLE IF NOT EXISTS option_chain_contracts (
    contract_index              INTEGER NOT NULL CHECK (contract_index >= 0),
    snapshot_id                 TEXT NOT NULL REFERENCES option_chain_snapshots(snapshot_id) ON DELETE CASCADE,
    contract_id                 TEXT NOT NULL,
    contract_symbol             TEXT,
    expiry                      TEXT NOT NULL,
    dte                         INTEGER CHECK (dte IS NULL OR dte >= 0),
    strike                      REAL NOT NULL CHECK (strike > 0),
    cp                          TEXT NOT NULL CHECK (cp IN ('CALL', 'PUT', 'C', 'P')),
    last_trade_timestamp_ms     INTEGER CHECK (last_trade_timestamp_ms IS NULL OR last_trade_timestamp_ms >= 0),
    last_price                  REAL CHECK (last_price IS NULL OR last_price >= 0),
    bid                         REAL CHECK (bid IS NULL OR bid >= 0),
    ask                         REAL CHECK (ask IS NULL OR ask >= 0),
    change                      REAL,
    percent_change              REAL,
    volume                      INTEGER CHECK (volume IS NULL OR volume >= 0),
    open_interest               INTEGER CHECK (open_interest IS NULL OR open_interest >= 0),
    implied_volatility          REAL CHECK (implied_volatility IS NULL OR implied_volatility >= 0),
    in_the_money                INTEGER CHECK (in_the_money IS NULL OR in_the_money IN (0, 1)),
    contract_size_json          TEXT,
    currency                    TEXT,
    quality_flags_json          TEXT NOT NULL,
    raw_payload_json            TEXT,
    contract_json               TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, contract_id),
    UNIQUE (snapshot_id, contract_index)
);
CREATE INDEX IF NOT EXISTS idx_option_chain_contracts_snapshot_expiry
    ON option_chain_contracts(snapshot_id, expiry, cp, strike);
CREATE INDEX IF NOT EXISTS idx_option_chain_contracts_contract
    ON option_chain_contracts(contract_id, snapshot_id);
 
 -- Provider-sourced daily OHLC history for realized-volatility research.
 CREATE TABLE IF NOT EXISTS market_price_bars (
     provider                TEXT NOT NULL,
     ticker                  TEXT NOT NULL,
     interval                TEXT NOT NULL CHECK (interval = '1d'),
     timestamp_ms            INTEGER NOT NULL CHECK (timestamp_ms >= 0),
     received_timestamp_ms   INTEGER NOT NULL CHECK (received_timestamp_ms >= 0),
     open                    REAL NOT NULL CHECK (open > 0),
     high                    REAL NOT NULL CHECK (high > 0),
     low                     REAL NOT NULL CHECK (low > 0),
     close                   REAL NOT NULL CHECK (close > 0),
     volume                  INTEGER CHECK (volume IS NULL OR volume >= 0),
     adjustment_basis        TEXT NOT NULL CHECK (adjustment_basis IN ('auto_adjusted', 'unadjusted')),
     metadata_json           TEXT NOT NULL DEFAULT '{}',
     PRIMARY KEY (provider, ticker, interval, timestamp_ms),
     CHECK (high >= open AND high >= close AND high >= low),
     CHECK (low <= open AND low <= close)
 );
 CREATE INDEX IF NOT EXISTS idx_market_price_bars_ticker_ts
     ON market_price_bars(ticker, interval, timestamp_ms DESC);
 CREATE INDEX IF NOT EXISTS idx_market_price_bars_provider_ticker_ts
     ON market_price_bars(provider, ticker, interval, timestamp_ms DESC);
 