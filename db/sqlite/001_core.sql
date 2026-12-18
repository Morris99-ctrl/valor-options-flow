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
