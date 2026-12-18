import math
import unittest
from datetime import datetime, timedelta, timezone

from packages.quant.bsm import price_option
from services.api.server import FlowServer


BASE_MS = 1_735_689_600_000
DAY_MS = 86_400_000


class TestIVRealizedEvaluationAPI(unittest.TestCase):
    def setUp(self):
        self.server = FlowServer(db_path=":memory:", host="127.0.0.1", port=0)

    def tearDown(self):
        self.server.store.close()

    def _make_snapshot(self, index, volatility):
        received_ms = BASE_MS + (80 + index * 2) * DAY_MS + 12 * 60 * 60 * 1000
        observed_date = datetime.fromtimestamp(
            received_ms / 1000.0,
            tz=timezone.utc,
        ).date()
        expiry = (observed_date + timedelta(days=30)).isoformat()
        contracts = []
        for strike in (90.0, 100.0, 110.0):
            for option_type in ("CALL", "PUT"):
                midpoint = price_option(
                    100.0,
                    strike,
                    30 / 365.0,
                    volatility,
                    option_type,
                    0.045,
                    0.0,
                )
                contracts.append({
                    "contract_id": f"NVDA:{index}:{strike}:{option_type}",
                    "expiry": expiry,
                    "dte": 30,
                    "strike": strike,
                    "cp": option_type,
                    "bid": max(0.001, midpoint * 0.995),
                    "ask": midpoint * 1.005,
                    "last_price": midpoint,
                    "last_trade_timestamp_ms": received_ms - 60_000,
                    "volume": 100,
                    "open_interest": 500,
                    "implied_volatility": volatility + 0.02,
                })
        return {
            "provider": "yfinance",
            "record_type": "option_chain_snapshot",
            "source_timestamp_ms": None,
            "received_timestamp_ms": received_ms,
            "snapshot_id": f"yfinance:NVDA:phase1n:{index}",
            "ticker": "NVDA",
            "expirations": [expiry],
            "contracts": contracts,
            "underlying": {
                "spot": 100.0,
                "source_timestamp_ms": received_ms - 30_000,
            },
            "is_synthetic": False,
            "quality_flags": [],
        }

    def _make_price_bars(self, *, provider="yfinance", count=160):
        bars = []
        previous = 100.0
        for index in range(count):
            close = 100.0 + index * 0.035 + (index % 5) * 0.11
            opening = previous
            bars.append({
                "provider": provider,
                "ticker": "NVDA",
                "interval": "1d",
                "timestamp_ms": BASE_MS + index * DAY_MS,
                "received_timestamp_ms": BASE_MS + index * DAY_MS + 1000,
                "open": opening,
                "high": max(opening, close) * 1.01,
                "low": min(opening, close) * 0.99,
                "close": close,
                "volume": 1000 + index,
                "adjustment_basis": "auto_adjusted",
            })
            previous = close
        return bars

    def _seed_history(self):
        snapshots = [
            self._make_snapshot(0, 0.24),
            self._make_snapshot(1, 0.26),
            self._make_snapshot(2, 0.29),
        ]
        for snapshot in snapshots:
            self.server.store.insert_option_chain_snapshot(snapshot)
        self.server.store.upsert_market_price_bars(self._make_price_bars())
        return snapshots

    def _query(self):
        return {
            "ticker": ["NVDA"],
            "provider": ["yfinance"],
            "limit": ["10"],
            "reference_dte": ["30"],
            "max_reference_dte_distance": ["5"],
            "min_history_observations": ["2"],
            "price_limit": ["200"],
        }

    def test_evaluation_endpoint_returns_horizon_metrics_and_paired_baselines(self):
        self._seed_history()
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            self._query(),
            b"",
        )

        self.assertEqual(status, 200)
        self.assertEqual(result["ticker"], "NVDA")
        self.assertEqual(result["provider"], "yfinance")
        self.assertEqual(result["status"], "available")
        self.assertIsNone(result["pooled_metrics"])
        self.assertEqual(result["outcome_count"], 3)
        self.assertEqual(len(result["horizons"]), 1)

        horizon = result["horizons"][0]
        self.assertEqual(horizon["target_sessions"], 21)
        self.assertEqual(horizon["matured_count"], 3)
        self.assertEqual(horizon["pending_count"], 0)
        self.assertEqual(horizon["eligible_matured_count"], 3)
        self.assertEqual(horizon["iv_metrics"]["sample_count"], 3)
        self.assertEqual(horizon["paired_benchmarks"]["20"]["paired_count"], 3)
        self.assertEqual(horizon["paired_benchmarks"]["60"]["paired_count"], 3)

        forward = result["forward_outcomes"]
        baselines = result["trailing_baselines"]
        self.assertEqual(forward["matured_count"], 3)
        self.assertEqual(baselines["observation_count"], 3)
        self.assertTrue(all(
            item["windows"]["20"]["status"] == "available"
            and item["windows"]["60"]["status"] == "available"
            for item in baselines["baselines"]
        ))

    def test_evaluation_endpoint_reuses_parameter_validation(self):
        query = self._query()
        query["reference_dte"] = ["0"]
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("reference_dte", result["error"])

    def test_evaluation_endpoint_requires_fixed_252_annualization(self):
        query = self._query()
        query["annualization_factor"] = ["365"]
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("fixed 252-session", result["error"])

    def test_evaluation_endpoint_requires_provider_when_histories_are_mixed(self):
        snapshots = self._seed_history()
        other = dict(snapshots[-1])
        other["provider"] = "other"
        other["snapshot_id"] = "other:NVDA:phase1n"
        other["received_timestamp_ms"] += 1
        self.server.store.insert_option_chain_snapshot(other)

        other_bars = self._make_price_bars(provider="other")
        self.server.store.upsert_market_price_bars(other_bars)
        query = self._query()
        query.pop("provider")
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("Multiple providers", result["error"])


    def test_statistical_inference_is_opt_in_and_preserves_phase_1n_metrics(self):
        self._seed_history()
        status, original = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            self._query(),
            b"",
        )
        self.assertEqual(status, 200)
        self.assertNotIn("statistical_inference", original)

        query = self._query()
        query["include_inference"] = ["true"]
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["horizons"], original["horizons"])
        self.assertEqual(result["forward_outcomes"], original["forward_outcomes"])
        self.assertEqual(result["trailing_baselines"], original["trailing_baselines"])
        self.assertIn("statistical_inference", result)
        inference = result["statistical_inference"]
        self.assertEqual(inference["status"], "insufficient_data")
        self.assertEqual(inference["horizons"][0]["selected_origin_count"], 3)
        self.assertEqual(
            inference["horizons"][0]["calibration"]["status"],
            "insufficient_sample",
        )

    def test_statistical_inference_query_parameters_fail_closed(self):
        self._seed_history()
        query = self._query()
        query["include_inference"] = ["sometimes"]
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("include_inference", result["error"])

        query = self._query()
        query["include_inference"] = ["true"]
        query["min_inference_samples"] = ["10"]
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("min_inference_samples", result["error"])


    def test_statistical_inference_endpoint_returns_eligible_matured_results(self):
        snapshots = [
            self._make_snapshot(index, 0.24 + (index % 9) * 0.003)
            for index in range(100)
        ]
        for snapshot in snapshots:
            self.server.store.insert_option_chain_snapshot(snapshot)
        self.server.store.upsert_market_price_bars(self._make_price_bars(count=320))

        query = self._query()
        query["limit"] = ["120"]
        query["price_limit"] = ["400"]
        query["include_inference"] = ["true"]
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )

        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "available")
        inference = result["statistical_inference"]
        self.assertEqual(inference["status"], "available")
        self.assertEqual(inference["coverage"]["selected_origin_count"], 100)
        self.assertEqual(inference["horizon_count"], 1)
        horizon = inference["horizons"][0]
        self.assertEqual(horizon["target_sessions"], 21)
        self.assertEqual(horizon["selected_origin_count"], 100)
        self.assertEqual(horizon["calibration"]["status"], "available")
        self.assertEqual(len(horizon["forecast_comparisons"]), 4)
        self.assertTrue(all(
            item["status"] == "available"
            and item["sample_count"] == 100
            and item["p_value"] is not None
            and item["holm_adjusted_p_value"] is not None
            for item in horizon["forecast_comparisons"]
        ))


    def test_walk_forward_models_are_opt_in_and_return_explicit_training_coverage(self):
        self._seed_history()
        query = self._query()
        query["include_models"] = ["true"]
        query["model_history_limit"] = ["252"]
        query["min_model_training_observations"] = ["252"]
        query["include_inference"] = ["true"]

        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 200)
        self.assertIn("model_forecasts", result)
        self.assertIn("model_evaluation", result)
        self.assertEqual(result["model_history"]["loaded_anchor_sample_count"], 3)
        self.assertEqual(result["model_history"]["minimum_garch_observations"], 500)
        self.assertEqual(result["model_history"]["minimum_gjr_garch_observations"], 500)
        self.assertEqual(result["model_history"]["maximum_gjr_garch_estimation_observations"], 1000)
        model_horizon = result["model_forecasts"]["horizons"][0]
        self.assertEqual(model_horizon["target_sessions"], 21)
        self.assertEqual(model_horizon["ewma_available_count"], 3)
        self.assertEqual(model_horizon["har_rv_available_count"], 0)
        self.assertEqual(model_horizon["garch_available_count"], 0)
        self.assertEqual(model_horizon["gjr_garch_available_count"], 0)
        self.assertTrue(all(
            item["models"]["har_rv"]["status"] == "insufficient_training_history"
            for item in model_horizon["forecast_records"]
        ))
        ewma_evaluation = result["model_evaluation"]["horizons"][0]["models"]["ewma"]
        self.assertEqual(ewma_evaluation["matured_forecast_count"], 3)
        inference_horizon = result["statistical_inference"]["horizons"][0]
        self.assertEqual(len(inference_horizon["model_forecast_comparisons"]), 24)
        self.assertTrue(all(
            item["status"] == "insufficient_paired_sample"
            for item in inference_horizon["model_forecast_comparisons"]
        ))

    def test_models_remain_absent_from_default_evaluation_response(self):
        self._seed_history()
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            self._query(),
            b"",
        )
        self.assertEqual(status, 200)
        self.assertNotIn("model_forecasts", result)
        self.assertNotIn("model_evaluation", result)

    def test_walk_forward_model_query_parameters_are_validated(self):
        self._seed_history()
        query = self._query()
        query["include_models"] = ["yes"]
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("include_models", result["error"])

        query = self._query()
        query["include_models"] = ["true"]
        query["min_model_training_observations"] = ["251"]
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("min_model_training_observations", result["error"])

        query = self._query()
        query["include_models"] = ["true"]
        query["min_garch_observations"] = ["499"]
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("min_garch_observations", result["error"])

        query = self._query()
        query["include_models"] = ["true"]
        query["min_gjr_garch_observations"] = ["499"]
        status, result = self.server._route_http(
            "GET",
            "/api/v1/options/iv-realized-evaluation",
            query,
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("min_gjr_garch_observations", result["error"])


if __name__ == "__main__":
    unittest.main()
