import unittest
from packages.db.store import SQLiteFlowStore
from services.alerts.worker import AlertEvaluator, format_discord_payload


class TestAlertEvaluator(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = SQLiteFlowStore(":memory:")
        self.store.init_schema()
        self.store.ensure_dev_defaults()

    def tearDown(self):
        self.store.close()

    async def test_rule_matching_cooldown_and_webhook_dispatch(self):
        sent_webhooks = []
        inapp_events = []

        def fake_sender(url, payload):
            sent_webhooks.append((url, payload))
            return "delivered", "HTTP 204"

        async def on_inapp(ev):
            inapp_events.append(ev)

        self.store.create_alert_rule(
            "dev-user",
            "NVDA Ask Sweeps",
            {"search": "NVDA", "side": "ASK", "tradeType": "SWEEP", "minPrem": 200000},
            channels=["push", "webhook"],
            webhook_url="https://discord.example/webhook",
        )

        evaluator = AlertEvaluator(
            self.store,
            cooldown_sec=30.0,
            on_inapp_alert=on_inapp,
            webhook_sender=fake_sender,
        )

        flow = {
            "flow_id": "f1",
            "ts_ms": 1797266069830,
            "ticker": "NVDA",
            "sector": "Semis",
            "contract_id": "NVDA_2026-12-18_140.0_C",
            "expiry": "2026-12-18",
            "dte": 4,
            "strike": 140.0,
            "cp": "CALL",
            "spot": 138.4,
            "bid": 4.0,
            "ask": 4.2,
            "price": 4.2,
            "size": 1000,
            "premium": 420000.0,
            "side": "ASK",
            "trade_type": "SWEEP",
            "intent": "OPEN",
            "sentiment": "BULL",
            "exchange": "MULTI",
            "day_volume": 1500,
            "open_interest": 400,
            "vol_oi_ratio": 3.75,
            "unusual_score": 88,
            "fill_count": 3,
        }

        # First print triggers both in-app and webhook
        res1 = await evaluator.evaluate_flow(flow)
        self.assertEqual(len(res1), 1)
        self.assertEqual(len(inapp_events), 1)
        self.assertEqual(len(sent_webhooks), 1)
        self.assertIn("embeds", sent_webhooks[0][1])

        # Second print on same contract within cooldown is deduplicated
        res2 = await evaluator.evaluate_flow({**flow, "flow_id": "f2"})
        self.assertEqual(len(res2), 0)

        deliveries = self.store.list_recent_alerts()
        self.assertEqual(len(deliveries), 2)

    def test_discord_payload_formatting(self):
        payload = format_discord_payload("Whales", {
            "ticker": "TSLA",
            "strike": 420.0,
            "cp": "CALL",
            "expiry": "2026-12-18",
            "dte": 4,
            "premium": 1250000.0,
            "size": 500,
            "price": 25.0,
            "side": "ASK",
            "trade_type": "BLOCK",
            "vol_oi_ratio": 2.4,
            "sentiment": "BULL",
            "unusual_score": 91,
        })
        self.assertEqual(payload["embeds"][0]["fields"][0]["value"], "$1.25M")



    async def test_gex_regime_shift_and_wall_alerts(self):
        inapp = []
        async def on_inapp(ev):
            inapp.append(ev)

        ev = AlertEvaluator(self.store, cooldown_sec=30.0, on_inapp_alert=on_inapp)
        # Baseline LONG GAMMA
        r0 = await ev.evaluate_gex_regime({
            "ticker": "SPY", "regime": "LONG GAMMA", "spot": 604.0,
            "gamma_flip": 600.0, "call_wall": 610.0, "put_wall": 595.0, "net_gex": 42.0,
        })
        self.assertEqual(len(r0), 0)

        # Shift to SHORT GAMMA + Put Wall break
        r1 = await ev.evaluate_gex_regime({
            "ticker": "SPY", "regime": "SHORT GAMMA", "spot": 594.5,
            "gamma_flip": 600.0, "call_wall": 610.0, "put_wall": 595.0, "net_gex": -18.5,
        })
        kinds = {x["alert_type"] for x in r1}
        self.assertIn("REGIME_SHIFT", kinds)
        self.assertIn("PUT_WALL", kinds)
        self.assertEqual(len(inapp), 2)


if __name__ == "__main__":
    unittest.main()
