CREATE EXTENSION IF NOT EXISTS "pgcrypto";

CREATE TABLE users (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email           TEXT UNIQUE NOT NULL,
    password_hash   TEXT NOT NULL,
    subscriber_type TEXT NOT NULL DEFAULT 'non_pro' CHECK (subscriber_type IN ('non_pro', 'pro')),
    opra_attestation_at TIMESTAMPTZ,
    two_fa_enabled  BOOLEAN NOT NULL DEFAULT FALSE,
    stripe_customer_id TEXT,
    plan_tier       TEXT NOT NULL DEFAULT 'free' CHECK (plan_tier IN ('free', 'active', 'pro_desk')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE watchlists (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    is_shared   BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE watchlist_items (
    watchlist_id UUID NOT NULL REFERENCES watchlists(id) ON DELETE CASCADE,
    ticker       TEXT NOT NULL,
    added_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (watchlist_id, ticker)
);

CREATE TABLE saved_presets (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    filter_json JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE alert_rules (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name            TEXT NOT NULL,
    filter_json     JSONB NOT NULL,
    channels        JSONB NOT NULL DEFAULT '["push"]'::jsonb, -- push, email, sms, discord, telegram
    webhook_url_enc TEXT,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    last_triggered_at TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE audit_logs (
    id          BIGSERIAL PRIMARY KEY,
    user_id     UUID REFERENCES users(id) ON DELETE SET NULL,
    action      TEXT NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_alert_rules_active ON alert_rules(user_id) WHERE is_active = TRUE;
CREATE INDEX idx_audit_logs_user_ts ON audit_logs(user_id, created_at DESC);

CREATE TABLE journal_entries (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    flow_id         TEXT,
    ticker          TEXT NOT NULL,
    contract_label  TEXT NOT NULL,
    direction       TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
    qty             INTEGER NOT NULL DEFAULT 1,
    entry_price     DOUBLE PRECISION NOT NULL,
    exit_price      DOUBLE PRECISION,
    status          TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'CLOSED')),
    realized_pnl    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    setup_tag       TEXT NOT NULL DEFAULT 'Flow Follow',
    notes           TEXT NOT NULL DEFAULT '',
    opened_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    closed_at       TIMESTAMPTZ
);

CREATE TABLE dark_pool_prints (
    print_id    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    ts_ms       BIGINT NOT NULL,
    ticker      TEXT NOT NULL,
    sector      TEXT NOT NULL,
    price       DOUBLE PRECISION NOT NULL,
    size        INTEGER NOT NULL,
    notional    DOUBLE PRECISION NOT NULL,
    venue       TEXT NOT NULL,
    print_type  TEXT NOT NULL CHECK (print_type IN ('DARK_POOL', 'BLOCK', 'SWEEP')),
    side        TEXT NOT NULL CHECK (side IN ('ASK', 'BID', 'MID')),
    pct_adv     DOUBLE PRECISION NOT NULL DEFAULT 0.0
);

CREATE TABLE saved_layouts (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    layout_json JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Provider option-chain observations are snapshots, never execution prints.
CREATE TABLE IF NOT EXISTS option_chain_snapshots (
    snapshot_id             TEXT PRIMARY KEY,
    ticker                  TEXT NOT NULL,
    provider                TEXT NOT NULL,
    record_type             TEXT NOT NULL CHECK (record_type = 'option_chain_snapshot'),
    source_timestamp_ms     BIGINT CHECK (source_timestamp_ms IS NULL OR source_timestamp_ms >= 0),
    received_timestamp_ms   BIGINT NOT NULL CHECK (received_timestamp_ms >= 0),
    is_synthetic            BOOLEAN NOT NULL,
    contract_count          INTEGER NOT NULL CHECK (contract_count >= 0),
    payload_sha256          CHAR(64) NOT NULL CHECK (length(payload_sha256) = 64),
    metadata_json           JSONB NOT NULL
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
    strike                      DOUBLE PRECISION NOT NULL CHECK (strike > 0),
    cp                          TEXT NOT NULL CHECK (cp IN ('CALL', 'PUT', 'C', 'P')),
    last_trade_timestamp_ms     BIGINT CHECK (last_trade_timestamp_ms IS NULL OR last_trade_timestamp_ms >= 0),
    last_price                  DOUBLE PRECISION CHECK (last_price IS NULL OR last_price >= 0),
    bid                         DOUBLE PRECISION CHECK (bid IS NULL OR bid >= 0),
    ask                         DOUBLE PRECISION CHECK (ask IS NULL OR ask >= 0),
    change                      DOUBLE PRECISION,
    percent_change              DOUBLE PRECISION,
    volume                      BIGINT CHECK (volume IS NULL OR volume >= 0),
    open_interest               BIGINT CHECK (open_interest IS NULL OR open_interest >= 0),
    implied_volatility          DOUBLE PRECISION CHECK (implied_volatility IS NULL OR implied_volatility >= 0),
    in_the_money                BOOLEAN,
    contract_size_json          JSONB,
    currency                    TEXT,
    quality_flags_json          JSONB NOT NULL,
    raw_payload_json            JSONB,
    contract_json               JSONB NOT NULL,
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
     timestamp_ms            BIGINT NOT NULL CHECK (timestamp_ms >= 0),
     received_timestamp_ms   BIGINT NOT NULL CHECK (received_timestamp_ms >= 0),
     open                    DOUBLE PRECISION NOT NULL CHECK (open > 0),
     high                    DOUBLE PRECISION NOT NULL CHECK (high > 0),
     low                     DOUBLE PRECISION NOT NULL CHECK (low > 0),
     close                   DOUBLE PRECISION NOT NULL CHECK (close > 0),
     volume                  BIGINT CHECK (volume IS NULL OR volume >= 0),
     adjustment_basis        TEXT NOT NULL CHECK (adjustment_basis IN ('auto_adjusted', 'unadjusted')),
     metadata_json           JSONB NOT NULL DEFAULT '{}'::jsonb,
     PRIMARY KEY (provider, ticker, interval, timestamp_ms),
     CHECK (high >= open AND high >= close AND high >= low),
     CHECK (low <= open AND low <= close)
 );
 CREATE INDEX IF NOT EXISTS idx_market_price_bars_ticker_ts
     ON market_price_bars(ticker, interval, timestamp_ms DESC);
 CREATE INDEX IF NOT EXISTS idx_market_price_bars_provider_ticker_ts
     ON market_price_bars(provider, ticker, interval, timestamp_ms DESC);
 