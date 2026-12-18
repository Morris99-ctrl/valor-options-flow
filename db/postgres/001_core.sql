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
