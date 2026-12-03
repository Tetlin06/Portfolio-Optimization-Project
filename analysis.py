"""Walk-forward equity screens, portfolio accounting and historical risk statistics."""

import numpy as np
import pandas as pd


SCREENS = ("Liquidity", "Momentum", "Low volatility", "Sector leaders")
STRATEGIES = ("Optimized blend", "Matched equal weight", "Universe equal weight")
WEIGHTING_CASES = ("Equal stocks / equal sleeves", "Sampled stocks / equal sleeves",
                   "Equal stocks / inverse-vol sleeves", "Sampled stocks / inverse-vol sleeves")
TRADING_DAYS = 252


def _daily_hurdle(annual_rate):
    if not np.isfinite(annual_rate) or annual_rate <= -1:
        raise ValueError("The annual risk-free rate must be finite and above -100%.")
    return np.expm1(np.log1p(annual_rate) / TRADING_DAYS)


def _select(momentum, volatility, liquidity, sectors, picks):
    """Choose one momentum leader per sector and picks assets for each other screen.

    Alphabetical input order resolves ties.
    """
    ranked = momentum.sort_values(ascending=False, kind="stable").index
    leaders = sectors.loc[ranked].drop_duplicates().index
    return {
        "Liquidity": liquidity.nlargest(picks).index,
        "Momentum": ranked[:picks],
        "Low volatility": volatility.nsmallest(picks).index,
        "Sector leaders": leaders,
    }


def _sample_weights(training, samples, rng, daily_hurdle):
    """Include the equal allocation and sample long-only weights on the simplex."""
    n = training.shape[1]
    equal = np.full(n, 1 / n)
    candidates = np.vstack((equal, rng.dirichlet(np.ones(n), size=samples)))
    covariance = np.atleast_2d(np.cov(training, rowvar=False, ddof=1))
    variances = np.einsum("ij,ij->i", candidates @ covariance, candidates)
    risks = np.sqrt(np.maximum(variances, 0))
    excess = candidates @ training.mean(axis=0) - daily_hurdle
    sharpe = np.divide(excess, risks, out=np.full_like(risks, -np.inf), where=risks > 1e-12)
    return candidates[sharpe.argmax()]


def apply_costs(gross, turnover, fee_bps):
    """Apply a fee per unit of one-way turnover before earning that day's return."""
    if not np.isfinite(fee_bps) or not 0 <= fee_bps < 10000:
        raise ValueError("fee_bps must be between 0 (inclusive) and 10,000 (exclusive).")
    if not gross.index.equals(turnover.index) or not gross.columns.equals(turnover.columns):
        raise ValueError("Gross returns and turnover must have matching dates and columns.")
    if fee_bps == 0:
        return gross.copy()
    return gross - (1 + gross) * (turnover * fee_bps / 10000)


def run_study(adj, raw, vol, sectors, *, lookback=126, hold=63, picks=6,
              samples=1500, seed=42, fee_bps=10, rf=0.0):
    """Fit using closes through the signal, buy at the next close, then let weights drift.

    adj and raw are aligned adjusted and unadjusted close matrices. vol is share
    volume. All three require a complete ordered calendar and identical columns.
    sectors maps each ticker to a sector. rf is an annual effective rate.
    """
    for name, value, lower in [("lookback", lookback, 2), ("hold", hold, 1),
                                ("picks", picks, 1), ("samples", samples, 1)]:
        if not isinstance(value, (int, np.integer)) or value < lower:
            raise ValueError(f"{name} must be an integer of at least {lower}.")
    dates = adj.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.hasnans or
            not dates.is_monotonic_increasing or not dates.is_unique or
            not adj.columns.is_unique or len(dates) < lookback + 3):
        raise ValueError("Provide unique ascending dates, unique tickers and enough history.")
    if not 1 <= picks <= len(adj.columns):
        raise ValueError("picks cannot exceed the number of assets.")
    for frame in (adj, raw, vol):
        if not dates.equals(frame.index) or not adj.columns.equals(frame.columns):
            raise ValueError("Adjusted prices, raw closes and volume must have identical axes.")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("All input observations must be finite.")
    if (adj <= 0).any().any() or (raw <= 0).any().any() or (vol < 0).any().any():
        raise ValueError("Prices must be positive and volume nonnegative.")
    tickers = adj.columns.sort_values()
    sectors = pd.Series(sectors).reindex(tickers)
    if sectors.isna().any():
        raise ValueError("Provide a sector for every ticker.")
    prices = adj[tickers].to_numpy(dtype=float)
    changes = prices[1:] / prices[:-1] - 1
    dollar_volume = raw[tickers] * vol[tickers]
    daily_hurdle = _daily_hurdle(rf)
    rng = np.random.default_rng(seed)
    n_assets = len(tickers)
    tracked = (*STRATEGIES, WEIGHTING_CASES[1], WEIGHTING_CASES[2])
    prior = np.zeros((len(tracked), n_assets))
    gross_blocks, turnover_blocks, targets, budgets, names, folds = [], [], [], [], [], []

    for signal in range(lookback, len(dates) - 2, hold):
        trade = signal + 1
        stop = min(trade + hold, len(dates) - 1)
        training = changes[signal - lookback:signal]
        momentum = pd.Series(prices[signal] / prices[signal - lookback] - 1, index=tickers)
        volatility = pd.Series(training.std(axis=0, ddof=1), index=tickers)
        liquidity = dollar_volume.iloc[signal - lookback + 1:signal + 1].mean()
        screens = _select(momentum, volatility, liquidity, sectors, picks)
        sleeves = np.zeros((len(SCREENS), n_assets))
        equal_sleeves = np.zeros_like(sleeves)
        for i, screen in enumerate(SCREENS):
            selected = screens[screen]
            positions = tickers.get_indexer(selected)
            weights = _sample_weights(training[:, positions], samples, rng, daily_hurdle)
            sleeves[i, positions] = weights
            equal_sleeves[i, positions] = 1 / len(positions)
            names.extend((dates[trade], screen, ticker, weight)
                         for ticker, weight in zip(selected, weights))

        sleeve_vol = (training @ sleeves.T).std(axis=0, ddof=1)
        stable = sleeve_vol <= 1e-12
        inverse = stable.astype(float) if stable.any() else 1 / sleeve_vol
        budget = inverse / inverse.sum()
        # Reuse the fitted budget for both inverse-volatility cases to isolate
        # the weighting change on the same selections and rebalance dates.
        weights = np.vstack((budget @ sleeves, equal_sleeves.mean(axis=0),
                             np.full(n_assets, 1 / n_assets), sleeves.mean(axis=0),
                             budget @ equal_sleeves))
        # Include the cash leg when computing turnover from the initial cash position.
        cash_change = np.abs(weights.sum(axis=1) - prior.sum(axis=1))
        turnover = 0.5 * (np.abs(weights - prior).sum(axis=1) + cash_change)
        assets = np.cumprod(1 + changes[trade:stop], axis=0)
        values = np.vstack((np.ones(len(tracked)), assets @ weights.T))
        gross = values[1:] / values[:-1] - 1
        prior = weights * assets[-1] / values[-1, :, None]
        held_dates = dates[trade + 1:stop + 1]
        block = pd.DataFrame(gross, index=held_dates, columns=tracked)
        booked = pd.DataFrame(0.0, index=held_dates, columns=tracked)
        booked.iloc[0] = turnover
        gross_blocks.append(block)
        turnover_blocks.append(booked)
        idx = pd.MultiIndex.from_product([[dates[trade]], STRATEGIES],
                                         names=["trade_date", "strategy"])
        targets.append(pd.DataFrame(weights[:len(STRATEGIES)], index=idx, columns=tickers))
        budgets.append(budget)
        folds.append((dates[signal], dates[trade], held_dates[0], held_dates[-1], len(held_dates)))

    folds = pd.DataFrame(folds, columns=["signal_date", "trade_date", "first_return",
                                         "last_return", "n_days"])
    gross, turnover = pd.concat(gross_blocks), pd.concat(turnover_blocks)
    net = apply_costs(gross, turnover, fee_bps)
    weighting_check = net[[STRATEGIES[1], WEIGHTING_CASES[1], WEIGHTING_CASES[2],
                           STRATEGIES[0]]].set_axis(WEIGHTING_CASES, axis=1)
    return {
        "gross": gross[list(STRATEGIES)], "net": net[list(STRATEGIES)],
        "turnover": turnover[list(STRATEGIES)], "weighting_check": weighting_check,
        "weights": pd.concat(targets), "folds": folds,
        "sleeve_weights": pd.DataFrame(budgets, index=pd.DatetimeIndex(folds["trade_date"]),
                                       columns=SCREENS),
        "selections": pd.DataFrame(names, columns=["trade_date", "screen", "ticker", "weight"]),
    }


def performance(returns, rf=0.0):
    """Annualized risk statistics and signed one-session historical loss measures.

    Drawdown is negative for a loss. VaR and ES are positive for losses and can
    be negative if the entire lower tail consists of gains.
    """
    if (returns.empty or not np.isfinite(returns.to_numpy()).all()
            or (returns <= -1).any().any()):
        raise ValueError("Provide a nonempty return panel with finite entries above -100%.")
    excess = returns - _daily_hurdle(rf)
    sd = returns.std(ddof=1)
    downside = np.sqrt(excess.clip(upper=0).pow(2).mean())
    wealth = np.vstack((np.ones(len(returns.columns)), (1 + returns).cumprod().to_numpy()))
    drawdown = wealth / np.maximum.accumulate(wealth, axis=0) - 1
    cutoff = returns.quantile(0.05)
    return pd.DataFrame({
        "CAGR": np.expm1(np.log1p(returns).mean() * TRADING_DAYS),
        "Ann. volatility": sd * np.sqrt(TRADING_DAYS),
        "Sharpe": excess.mean() / sd.where(sd > 1e-12) * np.sqrt(TRADING_DAYS),
        "Sortino": excess.mean() / downside.where(downside > 1e-12) * np.sqrt(TRADING_DAYS),
        "Max drawdown": drawdown.min(axis=0),
        "VaR 95% (1d)": -cutoff,
        "ES 95% (1d)": -returns.where(returns.le(cutoff, axis="columns")).mean(),
    })
