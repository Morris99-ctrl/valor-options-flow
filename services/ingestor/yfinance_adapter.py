"""Free market data & options chain adapter powered by yfinance (Yahoo Finance).

Provides real spot prices, 1m/5m intraday candlesticks, live-ish option chain
snapshots (bid, ask, lastPrice, volume, openInterest, impliedVolatility), and
Black-Scholes Delta, Gamma, Vanna, Charm, DEX, and GEX calculations (including
Gold options such as GLD / IAU / GDX) with built-in caching.
"""

import copy
import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from packages.quant.bsm import calculate_greeks

SECTOR_MAP = {
    "NVDA": "Semis", "AMD": "Semis", "AVGO": "Semis", "TSM": "Semis",
    "SPY": "Index", "QQQ": "Index", "IWM": "Index", "DIA": "Index",
    "AAPL": "Tech", "MSFT": "Tech", "META": "Tech", "GOOGL": "Tech", "PLTR": "Tech",
    "TSLA": "Consumer", "AMZN": "Consumer", "NFLX": "Consumer",
    "COIN": "Crypto", "MSTR": "Crypto", "HOOD": "Crypto",
    "GLD": "Gold", "IAU": "Gold", "GDX": "Gold", "SLV": "Metals",
}


def compute_bs_greeks(
    spot: float,
    strike: float,
    dte: float,
    sigma: float,
    cp: str,
    open_interest: float = 0.0,
    r: float = 0.045,
    q: float = 0.0,
    dealer_convention: str = "standard",
) -> Dict[str, float]:
    """Compute BSM sensitivities and exposure from explicit model inputs.

    Pricing sensitivities come from the canonical quantitative model. OI
    scaling and the configured dealer sign convention remain adapter concerns.
    """
    try:
        s = float(spot)
        k = float(strike)
        time_to_expiry_days = float(dte)
        vol = float(sigma)
        oi = float(open_interest)
        rate = float(r)
        dividend_yield = float(q)
    except (TypeError, ValueError) as exc:
        raise ValueError("spot, strike, dte, sigma, rates, and open_interest must be numeric") from exc

    if not all(math.isfinite(value) for value in (s, k, time_to_expiry_days, vol, oi, rate, dividend_yield)):
        raise ValueError("BSM inputs must be finite")
    if s <= 0 or k <= 0:
        raise ValueError("spot and strike must be positive")
    if time_to_expiry_days <= 0:
        raise ValueError("dte must be positive; intraday expiry requires a fractional time input")
    if vol <= 0:
        raise ValueError("sigma must be positive")
    if oi < 0:
        raise ValueError("open_interest cannot be negative")
    if str(cp).upper()[:1] not in {"C", "P"}:
        raise ValueError("cp must identify a call or put")

    option_type = str(cp).upper()[:1]
    greeks = calculate_greeks(
        spot=s,
        strike=k,
        time_to_expiry_years=time_to_expiry_days / 365.0,
        volatility=vol,
        option_type=option_type,
        risk_free_rate=rate,
        dividend_yield=dividend_yield,
    )
    delta = greeks["delta"]
    gamma = greeks["gamma"]
    vanna = greeks["vanna"]
    charm = greeks["charm"]

    sign = -1.0 if dealer_convention == "inverse" else 1.0
    gex_abs = (oi * 100.0 * gamma * s * s * 0.01) / 1e6
    gex = sign * (gex_abs if option_type == "C" else -gex_abs)

    dex_abs = (oi * 100.0 * abs(delta) * s) / 1e6
    dex = sign * (dex_abs if option_type == "C" else -dex_abs)

    vex = (oi * 100.0 * vanna * s * 0.01) / 1e6
    chex = (oi * 100.0 * charm * s / 365.0) / 1e6
    if option_type == "P":
        vex = -vex * 0.6
        chex = -chex * 0.6

    return {
        "delta": round(delta, 4),
        "gamma": round(gamma, 6),
        "vanna": round(vanna, 4),
        "charm": round(charm, 4),
        "gex": round(gex, 4),
        "dex": round(dex, 4),
        "vex": round(vex, 4),
        "chex": round(chex, 4),
    }

def _pandas_scalar(value: Any) -> Any:
    """Convert pandas/numpy scalar wrappers to ordinary Python values."""
    if value is None or type(value).__name__ in {"NAType", "NaTType"}:
        return None
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, datetime):
        try:
            value = item()
        except (ValueError, TypeError):
            pass
    if value is None or type(value).__name__ in {"NAType", "NaTType"}:
        return None
    return value


def _optional_float(value: Any) -> Optional[float]:
    value = _pandas_scalar(value)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("boolean is not a valid market numeric value")
    number = float(value)
    if math.isnan(number):
        return None
    return number


def _optional_integer(value: Any) -> Optional[int]:
    number = _optional_float(value)
    if number is None:
        return None
    if not number.is_integer():
        raise ValueError("expected an integer market-data value")
    return int(number)


def _datetime_to_epoch_ms(value: Any) -> Tuple[Optional[int], Optional[str]]:
    """Convert a provider datetime only when its timezone is explicit."""
    value = _pandas_scalar(value)
    if value is None:
        return None, "last_trade_timestamp_missing"
    if not isinstance(value, datetime):
        return None, "last_trade_timestamp_unrecognized"
    if value.tzinfo is None or value.utcoffset() is None:
        return None, "last_trade_timestamp_timezone_naive"
    return int(value.astimezone(timezone.utc).timestamp() * 1000), None


def _epoch_seconds_to_ms(value: Any) -> Optional[int]:
    number = _optional_float(value)
    if number is None:
        return None
    if not math.isfinite(number) or number < 0:
        raise ValueError("provider epoch seconds must be finite and non-negative")
    return int(number * 1000)


def _isoformat_or_none(value: Any) -> Optional[str]:
    value = _pandas_scalar(value)
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


DEFAULT_GOLD_FUTURES_RATIO = 10.86

FUTURES_MAP: Dict[str, Dict[str, Any]] = {
    "GLD": {"futures_symbol": "GC=F", "default_ratio": 10.86, "label": "COMEX Gold"},
    "IAU": {"futures_symbol": "GC=F", "default_ratio": 54.30, "label": "COMEX Gold"},
    "SPY": {"futures_symbol": "ES=F", "default_ratio": 10.02, "label": "E-Mini S&P 500"},
    "QQQ": {"futures_symbol": "NQ=F", "default_ratio": 41.25, "label": "E-Mini Nasdaq-100"},
}


def convert_profile_to_futures(profile: Dict[str, Any], ratio: Optional[float] = None) -> Dict[str, Any]:
    """Convert ETF option strikes/spot levels (GLD/SPY/QQQ) to Futures (GC=F/ES=F/NQ=F) equivalents."""
    tk = str(profile.get("ticker") or "GLD").strip().upper()
    cfg = FUTURES_MAP.get(tk, {"futures_symbol": "GC=F", "default_ratio": DEFAULT_GOLD_FUTURES_RATIO, "label": "Futures"})
    r = max(float(ratio if ratio is not None else cfg["default_ratio"]), 0.01)
    out = dict(profile)
    out["etf_spot"] = out.get("spot", 0.0)
    out["futures_converted"] = True
    out["futures_symbol"] = cfg["futures_symbol"]
    out["futures_label"] = cfg["label"]
    out["futures_ratio"] = round(r, 4)

    for key in ("spot", "gamma_flip", "max_pain", "call_wall", "put_wall", "momentum_trigger", "vol_trigger"):
        if key in out and out[key] is not None:
            out[key] = round(float(out[key]) * r, 2)

    def _conv_row(row: Dict[str, Any]) -> Dict[str, Any]:
        nr = dict(row)
        nr["etf_strike"] = nr.get("strike")
        nr["strike"] = round(float(nr["strike"]) * r, 2)
        if "call_gamma" in nr:
            nr["call_gamma"] = round(float(nr["call_gamma"]) / r, 6)
        if "put_gamma" in nr:
            nr["put_gamma"] = round(float(nr["put_gamma"]) / r, 6)
        return nr

    out["ladder"] = [_conv_row(x) for x in out.get("ladder", [])]
    out["call_walls"] = [_conv_row(x) for x in out.get("call_walls", [])]
    out["put_walls"] = [_conv_row(x) for x in out.get("put_walls", [])]

    if "net_gamma" in out and out["net_gamma"] is not None:
        out["net_gamma"] = round(float(out["net_gamma"]) / r, 6)

    if "surface" in out and isinstance(out["surface"], dict):
        surf = dict(out["surface"])
        surf["strikes"] = [round(float(s) * r, 2) for s in surf.get("strikes", [])]
        out["surface"] = surf

    if "contracts" in out and isinstance(out["contracts"], list):
        conv_contracts = []
        for c in out["contracts"]:
            nc = dict(c)
            nc["strike"] = round(float(nc["strike"]) * r, 2)
            nc["bid"] = round(float(nc.get("bid", 0.0)) * r, 2)
            nc["ask"] = round(float(nc.get("ask", 0.0)) * r, 2)
            nc["last"] = round(float(nc.get("last", 0.0)) * r, 2)
            nc["gamma"] = round(float(nc.get("gamma", 0.0)) / r, 6)
            conv_contracts.append(nc)
        out["contracts"] = conv_contracts

    return out


def convert_gold_profile_to_futures(profile: Dict[str, Any], ratio: Optional[float] = None) -> Dict[str, Any]:
    return convert_profile_to_futures(profile, ratio=ratio)


class YFinanceProvider:
    def __init__(
        self,
        tickers: Optional[List[str]] = None,
        cache_ttl_sec: float = 45.0,
        yf_module: Any = None,
    ):
        self.tickers = tickers or ["NVDA", "SPY", "QQQ", "GLD", "TSLA", "AAPL", "AMD", "META", "COIN"]
        self.cache_ttl_sec = cache_ttl_sec
        self._yf = yf_module
        self._chain_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._candle_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._price_history_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._gex_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._ratio_cache: Dict[str, Tuple[float, float]] = {}

    def _get_yf(self):
        if self._yf is not None:
            return self._yf
        try:
            import yfinance as yf  # type: ignore
            self._yf = yf
            return yf
        except ImportError as exc:
            raise RuntimeError(
                "yfinance is not installed. Run: pip install yfinance"
            ) from exc

    def fetch_candles(self, ticker: str, period: str = "1d", interval: str = "5m") -> Optional[Dict[str, Any]]:
        tk = ticker.strip().upper()
        now = time.monotonic()
        cached = self._candle_cache.get(tk)
        if cached and (now - cached[0]) < self.cache_ttl_sec:
            return cached[1]

        yf = self._get_yf()
        t_obj = yf.Ticker(tk)
        hist = t_obj.history(period=period, interval=interval)
        if hist is None or hist.empty:
            return None

        candles = []
        for idx, row in hist.iterrows():
            ts_sec = int(idx.timestamp()) if hasattr(idx, "timestamp") else int(time.time())
            o = round(float(row["Open"]), 2)
            h = round(float(row["High"]), 2)
            l = round(float(row["Low"]), 2)
            c = round(float(row["Close"]), 2)
            candles.append({"time": ts_sec, "open": o, "high": h, "low": l, "close": c})

        result = {
            "ticker": tk,
            "spot": candles[-1]["close"] if candles else 0.0,
            "candles": candles[-80:],
        }
        self._candle_cache[tk] = (now, result)
        return result

    def fetch_historical_bars(
        self,
        ticker: str,
        period: str = "2y",
    ) -> Optional[Dict[str, Any]]:
        """Fetch completed daily, auto-adjusted OHLC history for research.

        The current exchange-local session is excluded because its daily candle
        may still be forming. Provider bar timestamps are retained separately
        from the local receive timestamp.
        """
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("ticker must be a non-empty string")
        if period not in {"1y", "2y", "5y", "10y", "max"}:
            raise ValueError("period must be one of 1y, 2y, 5y, 10y, or max")
        tk = ticker.strip().upper()
        now = time.monotonic()
        cached = self._price_history_cache.get(f"{tk}:{period}")
        if cached and (now - cached[0]) < self.cache_ttl_sec:
            return copy.deepcopy(cached[1])

        yf = self._get_yf()
        ticker_obj = yf.Ticker(tk)
        history = ticker_obj.history(
            period=period,
            interval="1d",
            auto_adjust=True,
            actions=False,
        )
        if history is None or getattr(history, "empty", False):
            return None

        received_ms = int(time.time() * 1000)
        bars = []
        excluded = {
            "timezone_naive_timestamp": 0,
            "current_or_future_session": 0,
            "invalid_ohlc": 0,
        }
        for index, row in history.iterrows():
            tzinfo = getattr(index, "tzinfo", None)
            if tzinfo is None or index.utcoffset() is None:
                excluded["timezone_naive_timestamp"] += 1
                continue
            session_date = index.date()
            if session_date >= datetime.now(tzinfo).date():
                excluded["current_or_future_session"] += 1
                continue
            timestamp_ms = int(index.timestamp() * 1000)
            opening = _optional_float(row.get("Open"))
            high = _optional_float(row.get("High"))
            low = _optional_float(row.get("Low"))
            close = _optional_float(row.get("Close"))
            values = (opening, high, low, close)
            if (
                any(value is None or not math.isfinite(value) or value <= 0 for value in values)
                or high < max(opening, close, low)
                or low > min(opening, close, high)
            ):
                excluded["invalid_ohlc"] += 1
                continue
            volume = _optional_integer(row.get("Volume"))
            bars.append({
                "provider": "yfinance",
                "ticker": tk,
                "interval": "1d",
                "timestamp_ms": timestamp_ms,
                "received_timestamp_ms": received_ms,
                "open": opening,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "adjustment_basis": "auto_adjusted",
                "metadata": {
                    "provider_timestamp": index.isoformat(),
                    "provider_session_date": session_date.isoformat(),
                    "auto_adjust": True,
                },
            })

        bars.sort(key=lambda item: item["timestamp_ms"])
        if not bars:
            return None
        result = {
            "ticker": tk,
            "provider": "yfinance",
            "interval": "1d",
            "period": period,
            "adjustment_basis": "auto_adjusted",
            "received_timestamp_ms": received_ms,
            "bars": bars,
            "bar_count": len(bars),
            "excluded_counts": excluded,
            "timestamp_basis": "Yahoo daily bar timestamp",
            "interpretation_warning": (
                "The current exchange-local session is excluded to avoid using an incomplete daily candle. "
                "Yahoo historical bars are provider observations and may be restated after corporate actions."
            ),
        }
        self._price_history_cache[f"{tk}:{period}"] = (now, copy.deepcopy(result))
        return result

    def fetch_option_chain_snapshot(
        self,
        ticker: str,
        max_expiries: int = 2,
    ) -> Optional[Dict[str, Any]]:
        """Return a complete Yahoo option-chain snapshot without creating events.

        The top-level source timestamp is None because the option-chain response
        has no single source observation timestamp. Each contract retains its
        provider-supplied lastTradeDate separately. received_timestamp_ms is the
        local time after the selected chains have been retrieved.
        """
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("ticker must be a non-empty string")
        if isinstance(max_expiries, bool) or not isinstance(max_expiries, int):
            raise ValueError("max_expiries must be an integer")
        if not 1 <= max_expiries <= 20:
            raise ValueError("max_expiries must be between 1 and 20")

        tk = ticker.strip().upper()
        cache_key = f"{tk}:{max_expiries}"
        now_monotonic = time.monotonic()
        cached = self._chain_cache.get(cache_key)
        if cached and (now_monotonic - cached[0]) < self.cache_ttl_sec:
            return copy.deepcopy(cached[1])

        yf = self._get_yf()
        ticker_obj = yf.Ticker(tk)
        expirations = list(getattr(ticker_obj, "options", []) or [])[:max_expiries]
        if not expirations:
            return None

        contracts: List[Dict[str, Any]] = []
        quality_flags: List[str] = []
        underlying: Optional[Dict[str, Any]] = None
        today = datetime.now(timezone.utc).date()

        for expiry in expirations:
            try:
                expiry_date = datetime.strptime(expiry, "%Y-%m-%d").date()
            except (TypeError, ValueError):
                quality_flags.append("invalid_expiration:" + str(expiry))
                continue

            try:
                chain = ticker_obj.option_chain(expiry)
            except Exception as exc:
                quality_flags.append(
                    "option_chain_fetch_failed:" + expiry + ":" + type(exc).__name__
                )
                continue

            if underlying is None:
                raw_underlying = getattr(chain, "underlying", None)
                if isinstance(raw_underlying, dict):
                    underlying = dict(raw_underlying)
                elif raw_underlying is not None and hasattr(raw_underlying, "items"):
                    underlying = dict(raw_underlying.items())

            dte = max(0, (expiry_date - today).days)
            for cp_label, dataframe in (("CALL", chain.calls), ("PUT", chain.puts)):
                if dataframe is None or getattr(dataframe, "empty", False):
                    continue

                for _, row in dataframe.iterrows():
                    row_get = row.get
                    contract_flags: List[str] = []

                    strike = _optional_float(row_get("strike"))
                    if strike is None or not math.isfinite(strike) or strike <= 0:
                        quality_flags.append("contract_skipped_invalid_strike:" + expiry + ":" + cp_label)
                        continue

                    raw_symbol = _pandas_scalar(row_get("contractSymbol"))
                    contract_symbol = (
                        str(raw_symbol).strip()
                        if raw_symbol is not None and str(raw_symbol).strip()
                        else None
                    )
                    if contract_symbol:
                        contract_id = contract_symbol
                    else:
                        contract_id = f"{tk}_{expiry}_{strike:g}_{cp_label[0]}"
                        contract_flags.append("contract_id_derived_from_terms")

                    last_trade_timestamp_ms, timestamp_flag = _datetime_to_epoch_ms(
                        row_get("lastTradeDate")
                    )
                    if timestamp_flag:
                        contract_flags.append(timestamp_flag)

                    bid = _optional_float(row_get("bid"))
                    ask = _optional_float(row_get("ask"))
                    last_price = _optional_float(row_get("lastPrice"))
                    volume = _optional_integer(row_get("volume"))
                    open_interest = _optional_integer(row_get("openInterest"))
                    implied_volatility = _optional_float(row_get("impliedVolatility"))
                    change = _optional_float(row_get("change"))
                    percent_change = _optional_float(row_get("percentChange"))
                    in_the_money = _pandas_scalar(row_get("inTheMoney"))
                    contract_size = _pandas_scalar(row_get("contractSize"))
                    currency = _pandas_scalar(row_get("currency"))

                    if bid is None:
                        contract_flags.append("missing_bid")
                    if ask is None:
                        contract_flags.append("missing_ask")
                    if last_price is None:
                        contract_flags.append("missing_last_price")
                    if volume is None:
                        contract_flags.append("missing_volume")
                    if open_interest is None:
                        contract_flags.append("missing_open_interest")
                    if implied_volatility is None:
                        contract_flags.append("missing_implied_volatility")

                    contracts.append({
                        "contract_id": contract_id,
                        "contract_symbol": contract_symbol,
                        "expiry": expiry,
                        "dte": dte,
                        "strike": strike,
                        "cp": cp_label,
                        "last_trade_timestamp_ms": last_trade_timestamp_ms,
                        "last_price": last_price,
                        "bid": bid,
                        "ask": ask,
                        "change": change,
                        "percent_change": percent_change,
                        "volume": volume,
                        "open_interest": open_interest,
                        "implied_volatility": implied_volatility,
                        "in_the_money": in_the_money,
                        "contract_size": contract_size,
                        "currency": currency,
                        "quality_flags": contract_flags,
                        "raw_payload": {
                            "contractSymbol": contract_symbol,
                            "lastTradeDate": _isoformat_or_none(row_get("lastTradeDate")),
                            "strike": strike,
                            "lastPrice": last_price,
                            "bid": bid,
                            "ask": ask,
                            "change": change,
                            "percentChange": percent_change,
                            "volume": volume,
                            "openInterest": open_interest,
                            "impliedVolatility": implied_volatility,
                            "inTheMoney": in_the_money,
                            "contractSize": contract_size,
                            "currency": currency,
                        },
                    })

        received_timestamp_ms = int(time.time() * 1000)
        underlying_record: Optional[Dict[str, Any]] = None
        if underlying is not None:
            raw_spot = underlying.get("regularMarketPrice")
            underlying_spot = _optional_float(raw_spot)
            raw_underlying_time = underlying.get("regularMarketTime")
            underlying_timestamp_ms = _epoch_seconds_to_ms(raw_underlying_time)
            underlying_record = {
                "spot": underlying_spot,
                "source_timestamp_ms": underlying_timestamp_ms,
                "currency": underlying.get("currency"),
                "source": "option_chain_underlying",
            }
            if underlying_spot is None:
                quality_flags.append("underlying_spot_unavailable")

        snapshot = {
            "provider": "yfinance",
            "record_type": "option_chain_snapshot",
            "source_timestamp_ms": None,
            "received_timestamp_ms": received_timestamp_ms,
            "snapshot_id": f"yfinance:{tk}:{received_timestamp_ms}:{uuid.uuid4().hex}",
            "ticker": tk,
            "expirations": list(expirations),
            "contracts": contracts,
            "underlying": underlying_record,
            "is_synthetic": False,
            "quality_flags": quality_flags,
        }

        from packages.market_data.contracts import validate_record
        snapshot = validate_record(snapshot)
        self._chain_cache[cache_key] = (time.monotonic(), copy.deepcopy(snapshot))
        return snapshot

    def fetch_futures_ratio(self, ticker: str = "GLD") -> float:
        """Compute live Futures/ETF conversion ratio (GC=F/GLD, ES=F/SPY, NQ=F/QQQ) with fallback."""
        tk = (ticker or "GLD").strip().upper()
        cfg = FUTURES_MAP.get(tk)
        if not cfg:
            return 1.0
        now = time.monotonic()
        cached = self._ratio_cache.get(tk)
        if cached and (now - cached[0]) < self.cache_ttl_sec:
            return cached[1]
        ratio = float(cfg["default_ratio"])
        try:
            fut_c = self.fetch_candles(cfg["futures_symbol"])
            etf_c = self.fetch_candles(tk)
            if fut_c and etf_c and fut_c.get("spot", 0) > 0 and etf_c.get("spot", 0) > 0:
                ratio = round(float(fut_c["spot"]) / float(etf_c["spot"]), 4)
        except Exception:
            pass
        self._ratio_cache[tk] = (now, ratio)
        return ratio

    def fetch_gold_futures_ratio(self) -> float:
        return self.fetch_futures_ratio("GLD")

    def fetch_option_chain_greeks(
        self,
        ticker: str = "GLD",
        dte_scope: str = "ALL",
        max_expiries: int = 3,
        strike_limit: int = 25,
        convert_futures: bool = False,
        r: float = 0.045,
        q: float = 0.0,
        dealer_convention: str = "standard",
    ) -> Optional[Dict[str, Any]]:
        """Fetch yfinance option chain and compute Delta, Gamma, VEX, CHEX, DEX, and GEX."""
        tk = (ticker or "GLD").strip().upper()
        cache_key = f"{tk}:{dte_scope}:{strike_limit}:{dealer_convention}:{r}:{q}"
        now = time.monotonic()
        cached = self._gex_cache.get(cache_key)
        if cached and (now - cached[0]) < self.cache_ttl_sec:
            prof = cached[1]
            if convert_futures and tk in FUTURES_MAP:
                return convert_profile_to_futures(prof, self.fetch_futures_ratio(tk))
            return prof

        yf = self._get_yf()
        t_obj = yf.Ticker(tk)
        candle_info = self.fetch_candles(tk)
        spot = candle_info["spot"] if candle_info and candle_info["spot"] > 0 else 0.0
        if spot <= 0:
            fast = getattr(t_obj, "fast_info", None)
            if fast and getattr(fast, "last_price", None):
                spot = float(fast.last_price)
        if spot <= 0:
            return None

        all_expiries = list(getattr(t_obj, "options", []) or [])
        if not all_expiries:
            return None

        today = datetime.now(timezone.utc).date()
        max_dte_map = {"0DTE": 0, "1W": 7, "2W": 14, "1M": 35}
        max_dte = max_dte_map.get(dte_scope.upper())

        chosen_expiries: List[Tuple[str, int]] = []
        for exp_str in all_expiries:
            try:
                exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
                dte = max(0, (exp_date - today).days)
            except Exception:
                continue
            # Date-only expiry metadata is insufficient to value an option
            # expiring today with an intraday time-to-expiry assumption.
            if dte == 0:
                continue
            if max_dte is None or dte <= max_dte:
                chosen_expiries.append((exp_str, dte))
            if len(chosen_expiries) >= max_expiries:
                break
        if not chosen_expiries and dte_scope.upper() != "0DTE":
            for exp_str in all_expiries[:max_expiries]:
                try:
                    dte = max(0, (datetime.strptime(exp_str, "%Y-%m-%d").date() - today).days)
                    if dte > 0:
                        chosen_expiries.append((exp_str, dte))
                except Exception:
                    continue

        strikes_map: Dict[float, Dict[str, Any]] = {}
        contracts: List[Dict[str, Any]] = []
        call_prem_tot = 0.0
        put_prem_tot = 0.0

        for exp_str, dte in chosen_expiries:
            try:
                chain = t_obj.option_chain(exp_str)
            except Exception:
                continue

            for cp_label, df in (("CALL", chain.calls), ("PUT", chain.puts)):
                if df is None or df.empty:
                    continue
                for _, row in df.iterrows():
                    strike = float(row["strike"])
                    if not (spot * 0.85 <= strike <= spot * 1.15):
                        continue
                    oi = _optional_integer(row.get("openInterest"))
                    vol = _optional_integer(row.get("volume"))
                    iv = _optional_float(row.get("impliedVolatility"))
                    last_px = _optional_float(row.get("lastPrice"))
                    bid = _optional_float(row.get("bid"))
                    ask = _optional_float(row.get("ask"))

                    # Open interest and IV are required inputs for exposure
                    # estimates. Missing values are not replaced with defaults.
                    if oi is None or iv is None or iv <= 0:
                        continue
                    if oi <= 0 and (vol is None or vol <= 0):
                        continue

                    g = compute_bs_greeks(
                        spot, strike, dte, iv, cp_label, oi,
                        r=r, q=q, dealer_convention=dealer_convention,
                    )
                    notional = (
                        round(last_px * vol * 100.0, 2)
                        if last_px is not None and vol is not None
                        else 0.0
                    )
                    if cp_label == "CALL":
                        call_prem_tot += notional
                    else:
                        put_prem_tot += notional

                    if strike not in strikes_map:
                        strikes_map[strike] = {
                            "strike": strike,
                            "call_gex": 0.0, "put_gex": 0.0, "net_gex": 0.0,
                            "call_dex": 0.0, "put_dex": 0.0, "net_dex": 0.0,
                            "call_delta": 0.0, "put_delta": 0.0,
                            "call_gamma": 0.0, "put_gamma": 0.0,
                            "vex": 0.0, "chex": 0.0,
                            "call_oi": 0, "put_oi": 0,
                            "call_vol": 0, "put_vol": 0,
                            "call_notional": 0.0, "put_notional": 0.0,
                            "iv": round(iv * 100.0, 1),
                        }

                    entry = strikes_map[strike]
                    if cp_label == "CALL":
                        entry["call_gex"] += g["gex"]
                        entry["call_dex"] += g["dex"]
                        entry["call_delta"] = g["delta"]
                        entry["call_gamma"] = max(entry["call_gamma"], g["gamma"])
                        entry["call_oi"] += oi
                        entry["call_vol"] += vol if vol is not None else 0
                        entry["call_notional"] += notional
                    else:
                        entry["put_gex"] += g["gex"]
                        entry["put_dex"] += g["dex"]
                        entry["put_delta"] = g["delta"]
                        entry["put_gamma"] = max(entry["put_gamma"], g["gamma"])
                        entry["put_oi"] += oi
                        entry["put_vol"] += vol if vol is not None else 0
                        entry["put_notional"] += notional
                    entry["vex"] += g["vex"]
                    entry["chex"] += g["chex"]
                    entry["iv"] = round((entry["iv"] + iv * 100.0) / 2.0, 1)

                    contracts.append({
                        "ticker": tk,
                        "expiry": exp_str,
                        "dte": dte,
                        "strike": strike,
                        "cp": cp_label,
                        "bid": round(bid, 2) if bid is not None else None,
                        "ask": round(ask, 2) if ask is not None else None,
                        "last": round(last_px, 2) if last_px is not None else None,
                        "iv": round(iv * 100.0, 1),
                        "oi": oi,
                        "volume": vol,
                        "delta": g["delta"],
                        "gamma": g["gamma"],
                        "gex": g["gex"],
                        "dex": g["dex"],
                    })

        if not strikes_map:
            return None

        ladder = sorted(strikes_map.values(), key=lambda x: abs(x["strike"] - spot))[:strike_limit]
        ladder.sort(key=lambda x: x["strike"])

        for s in ladder:
            s["call_gex"] = round(s["call_gex"], 2)
            s["put_gex"] = round(s["put_gex"], 2)
            s["net_gex"] = round(s["call_gex"] + s["put_gex"], 2)
            s["call_dex"] = round(s["call_dex"], 2)
            s["put_dex"] = round(s["put_dex"], 2)
            s["net_dex"] = round(s["call_dex"] + s["put_dex"], 2)
            s["vex"] = round(s["vex"], 2)
            s["chex"] = round(s["chex"], 2)

        total_call_gex = round(sum(x["call_gex"] for x in ladder), 2)
        total_put_gex = round(sum(x["put_gex"] for x in ladder), 2)
        net_gex = round(total_call_gex + total_put_gex, 2)
        net_dex = round(sum(x["net_dex"] for x in ladder), 2)
        net_gamma = round(sum(x["call_gamma"] + x["put_gamma"] for x in ladder), 4)

        call_walls = sorted(ladder, key=lambda x: x["call_gex"], reverse=True)[:3]
        put_walls = sorted(ladder, key=lambda x: x["put_gex"])[:3]

        step = 5.0 if spot > 400 else 2.5 if spot > 150 else 1.0
        atm = round(spot / step) * step

        gamma_flip = atm - step
        for i in range(1, len(ladder)):
            if (ladder[i - 1]["net_gex"] <= 0 <= ladder[i]["net_gex"]) or (ladder[i - 1]["net_gex"] >= 0 >= ladder[i]["net_gex"]):
                gamma_flip = ladder[i]["strike"]
                break

        max_pain = atm
        best_pain = float("inf")
        for cand in ladder:
            k_c = cand["strike"]
            pain = sum(
                max(0.0, k_c - x["strike"]) * x["call_oi"] + max(0.0, x["strike"] - k_c) * x["put_oi"]
                for x in ladder
            )
            if pain < best_pain:
                best_pain = pain
                max_pain = k_c

        avg_iv = round(sum(x["iv"] for x in ladder) / max(1, len(ladder)), 1)
        dte_buckets = [1, 7, 14, 30, 60]
        surface_strikes = [x["strike"] for x in ladder[::max(1, len(ladder) // 8)]][:8]
        surface_z = [
            [round(avg_iv * (1.0 + 1.8 * ((sk - spot) / max(spot, 1.0)) ** 2 - 0.35 * ((sk - spot) / max(spot, 1.0))) * (1.0 + 0.08 * math.sqrt(14.0 / d_val)), 2) for d_val in dte_buckets]
            for sk in surface_strikes
        ]

        contracts.sort(key=lambda c: abs(c["gex"]), reverse=True)
        res = {
            "ticker": tk,
            "asset_class": SECTOR_MAP.get(tk, "Equity"),
            "source": "yfinance",
            "methodology": {"model": "Black-Scholes-Merton (European approx.)", "r": r, "q": q, "dealer_convention": dealer_convention, "oi_cadence": "daily"},
            "spot": round(spot, 2),
            "regime": "LONG GAMMA" if net_gex >= 0 else "SHORT GAMMA",
            "bias": "BULLISH BIAS" if call_prem_tot >= put_prem_tot else "BEARISH BIAS",
            "net_gex": net_gex,
            "net_dex": net_dex,
            "net_gamma": net_gamma,
            "total_call_gex": total_call_gex,
            "total_put_gex": total_put_gex,
            "gamma_flip": gamma_flip,
            "max_pain": max_pain,
            "avg_iv": avg_iv,
            "vol_regime": "SUPPRESSED" if avg_iv < 28 else "ELEVATED",
            "call_prem": round(call_prem_tot, 2),
            "put_prem": round(put_prem_tot, 2),
            "call_wall": call_walls[0]["strike"] if call_walls else atm + step,
            "put_wall": put_walls[0]["strike"] if put_walls else atm - step,
            "momentum_trigger": round(atm + step * 0.5, 2),
            "vol_trigger": round(gamma_flip - step * 0.5, 2),
            "call_walls": call_walls,
            "put_walls": put_walls,
            "ladder": ladder,
            "contracts": contracts[:40],
            "surface": {
                "strikes": surface_strikes,
                "dtes": dte_buckets,
                "z": surface_z,
            },
        }
        self._gex_cache[cache_key] = (now, res)
        if convert_futures and tk in FUTURES_MAP:
            return convert_profile_to_futures(res, self.fetch_futures_ratio(tk))
        return res
