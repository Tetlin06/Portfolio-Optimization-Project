"""Input panels for the portfolio notebook. No network access in demo mode."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday,
)

# A fixed, intentionally small US stock universe. This is not historical index membership.
SECTOR_GROUPS = {
    "Technology": ("AAPL", "MSFT", "NVDA"),
    "Financials": ("JPM", "GS", "BAC"),
    "Health care": ("JNJ", "PFE", "MRK"),
    "Energy": ("XOM", "CVX", "COP"),
    "Consumer discretionary": ("AMZN", "HD", "LOW"),
    "Consumer staples": ("PG", "KO", "PEP"),
    "Industrials": ("CAT", "HON", "UPS"),
    "Communication services": ("GOOGL", "META", "DIS"),
}
TICKERS = tuple(t for group in SECTOR_GROUPS.values() for t in group)
DEMO_END = "2026-12-03"  # exclusive; freeze the default example so repeated runs agree
SEED = 271828
FIELDS = ("Adj Close", "Close", "Volume")


class _USStockClosures(AbstractHolidayCalendar):
    # US equity exchanges stay open on the preceding Friday when New Year is Saturday.
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
        Holiday("Carter national day of mourning", year=2025, month=1, day=9),
    ]


def _sessions(start, end):
    """US stock sessions, including early closes. End is exclusive."""
    # See nyse.com/trade/hours-calendars. Keep coverage explicit. Beyond the
    # published period a maintained exchange calendar is safer than guessing.
    if start < pd.Timestamp("2022-01-01") or end > pd.Timestamp("2029-01-01"):
        try:
            import exchange_calendars as xcals
        except ImportError as exc:
            raise ValueError("Outside the built-in 2022–2028 calendar. Install an up-to-date "
                             "exchange_calendars package and rerun for these dates.") from exc
        cal = xcals.get_calendar("XNYS", start=start, end=end)
        dates = cal.sessions_in_range(start, end - pd.Timedelta(days=1))
        return pd.DatetimeIndex(dates).tz_localize(None).rename("Date")
    weekdays = pd.bdate_range(start, end, inclusive="left", name="Date")
    return weekdays.difference(_USStockClosures().holidays(start, end)).rename("Date")


def _as_date(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("A valid as_of date is required.")
    if stamp.tz is not None:
        stamp = stamp.tz_convert("America/New_York").tz_localize(None)
    return stamp.normalize()


def _demo(index):
    """Illustrative common, sector and company shocks with alternating volatility regimes."""
    rng = np.random.default_rng(SEED)
    n, k = len(index), len(TICKERS)
    sector_id = np.repeat(np.arange(len(SECTOR_GROUPS)), 3)
    # Simulated periods of broad market stress recur on a fixed schedule.
    t = np.arange(n)
    stressed = ((t % 350) >= 170) & ((t % 350) < 235)
    market = np.where(stressed, -0.0007, 0.00042) + rng.normal(size=n) * np.where(stressed, 0.018, 0.008)
    sector = rng.normal(0, 0.0065, (n, len(SECTOR_GROUPS)))
    firm = rng.normal(size=(n, k)) * rng.uniform(0.006, 0.0145, k)
    logret = market[:, None] * rng.uniform(0.72, 1.22, k) + sector[:, sector_id] + firm
    levels = rng.uniform(35, 150, k) * np.exp(np.cumsum(logret, axis=0))
    # Price-only paths include illustrative quarterly cash distributions.
    dividends = np.where((t[:, None] % 63) == 0, rng.uniform(0, 0.007, k), 0.0)
    raw = levels * np.exp(-np.cumsum(dividends, axis=0))
    shares = np.rint(rng.uniform(2.0e6, 14e6, k) * np.exp(
        rng.normal(0, 0.21, (n, k)) + 0.20 * stressed[:, None]))
    symbols = [f"SIM-{i:02d}" for i in range(1, k + 1)]
    matrices = [pd.DataFrame(a, index=index, columns=symbols) for a in (levels, raw, shares)]
    return matrices, symbols


def _download(start, end):
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Live mode needs yfinance. Install the project dependencies.") from exc
    try:
        data = yf.download(list(TICKERS), start=start.date().isoformat(),
                           end=end.date().isoformat(), interval="1d",
                           auto_adjust=False, group_by="column", progress=False,
                           threads=False, timeout=20)
    except Exception as exc:
        raise RuntimeError(f"Yahoo Finance download failed ({type(exc).__name__}). "
                           "Use demo mode explicitly for an offline run.") from exc
    if data is None or data.empty or not isinstance(data.columns, pd.MultiIndex):
        raise ValueError("Yahoo Finance returned no usable panel. Check connectivity or provider access.")
    matrices = []
    for field in FIELDS:
        if field not in data.columns.get_level_values(0):
            raise ValueError(f"Yahoo Finance response missing field: {field}")
        matrices.append(data[field])
    return matrices, f"Yahoo Finance daily observations via yfinance {yf.__version__}"


def _read_snapshot(path, end):
    # Users can keep their own observed quotes outside the repository. No automatic caching.
    path = Path(path).expanduser()
    meta_path = path.with_suffix(".json")
    if not meta_path.is_file():
        raise ValueError("Private CSV requires a .json sidecar with source and exclusive as_of date.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta.get("source"), str) or not meta["source"].strip():
        raise ValueError("Private CSV sidecar must identify its source.")
    if _as_date(meta.get("as_of")) != end:
        raise ValueError("Private CSV as_of date does not match the requested exclusive cutoff.")
    table = pd.read_csv(path, usecols=["Date", "Ticker", *FIELDS])
    if table.duplicated(["Date", "Ticker"]).any():
        raise ValueError("Private CSV has duplicate date/ticker rows.")
    table["Date"] = pd.to_datetime(table["Date"], errors="raise")
    wide = [table.pivot(index="Date", columns="Ticker", values=f) for f in FIELDS]
    return wide, meta["source"].strip()


def _validate(matrices, index, symbols):
    result = []
    for field, frame in zip(FIELDS, matrices, strict=True):
        frame = frame.copy()
        dates = pd.DatetimeIndex(frame.index)
        # Daily provider timestamps label the session in its exchange timezone.
        if dates.tz is not None:
            dates = dates.tz_localize(None)
        if not dates.equals(dates.normalize()) or dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError(f"{field} must have unique, ordered daily session labels.")
        frame.index = dates.rename("Date")
        if not dates.equals(index):
            missing, extra = index.difference(dates), dates.difference(index)
            details = [f"{key}: {len(days)} ({', '.join(days[:3].strftime('%Y-%m-%d'))})"
                       for key, days in (("missing", missing), ("unexpected", extra)) if len(days)]
            raise ValueError(f"{field} session coverage differs from the US exchange calendar "
                             f"({'; '.join(details)}). Last required session: {index[-1].date()}.")
        if frame.columns.has_duplicates or set(frame.columns) != set(symbols):
            raise ValueError(f"{field} ticker coverage differs from the expected universe. "
                             f"Missing: {sorted(set(symbols) - set(frame.columns))}; "
                             f"unexpected: {sorted(set(frame.columns) - set(symbols))}.")
        frame = frame.loc[:, symbols].astype(float)
        frame.columns.name = "Ticker"
        valid = np.isfinite(frame.to_numpy()) & (frame.to_numpy() > 0)
        if not valid.all():
            row, col = np.argwhere(~valid)[0]
            raise ValueError(f"Missing or nonpositive {field} for {symbols[col]} on "
                             f"{frame.index[row].date()}. Quotes are never forward-filled.")
        result.append(frame)
    return result


def load_panel(mode, as_of=None):
    """Return (adjusted_close, close, share_volume, sectors, provenance).

    mode='demo' generates deterministic fictional observations. mode='live' uses
    Yahoo Finance or an explicitly supplied private snapshot. Pass as_of as an
    exclusive New York calendar date, so an in-progress session never enters
    the simulation. Liquid US stocks are selected in hindsight in live mode.
    """
    if mode not in {"demo", "live"}:
        raise ValueError("mode must be 'demo' or 'live'.")
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    end = _as_date(as_of) if as_of is not None else (_as_date(DEMO_END) if mode == "demo" else today)
    if mode == "live" and end > today:
        raise ValueError("Future live cutoff would allow an incomplete or unavailable session.")
    start = end - pd.DateOffset(years=4)
    dates = _sessions(start, end)
    if mode == "demo":
        matrices, symbols = _demo(dates)
        source = f"Synthetic market, sector and company shocks; fixed seed {SEED}"
    else:
        snapshot = os.getenv("PORTFOLIO_QUOTES_CSV")
        matrices, source = _read_snapshot(snapshot, end) if snapshot else _download(start, end)
        symbols = list(TICKERS)
    adj, raw, volume = _validate(matrices, dates, symbols)
    sectors = pd.Series([s for s, ts in SECTOR_GROUPS.items() for _ in ts],
                        index=adj.columns, name="Sector")
    info = {"mode": mode, "source": source, "as_of": end.date().isoformat(),
            "first_date": adj.index[0].date().isoformat(), "last_date": adj.index[-1].date().isoformat(),
            "sessions": len(adj), "assets": len(symbols), "lag_calendar_days": (end - adj.index[-1]).days}
    return adj, raw, volume, sectors, info
