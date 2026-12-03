import unittest

import numpy as np
import pandas as pd

from analysis import SCREENS, STRATEGIES, WEIGHTING_CASES, apply_costs, performance, run_study


class PortfolioStudyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        dates = pd.bdate_range("2024-01-02", periods=45)
        tickers = list("ABCDEF")
        changes = rng.normal(np.linspace(-0.001, 0.003, 6), 0.015, (45, 6))
        self.adj = pd.DataFrame(100 * np.cumprod(1 + changes, axis=0), dates, tickers)
        self.raw = self.adj * np.array([0.95, 1.02, 1.1, 0.98, 1, 1.03])
        self.volume = pd.DataFrame(rng.integers(1000, 100000, (45, 6)), dates, tickers)
        self.sectors = dict(zip(tickers, ["Tech", "Food", "Energy"] * 2))
        self.params = dict(lookback=12, hold=7, picks=3, samples=50)

    def study(self, **extra):
        return run_study(self.adj, self.raw, self.volume, self.sectors,
                         **(self.params | extra))

    def test_signal_and_execution_lag(self):
        before = self.study()
        first = before["folds"].iloc[0]
        dates = self.adj.index
        self.assertEqual(list(first.iloc[:3]), list(dates[[12, 13, 14]]))
        # Even the trade close remains unseen during fitting. Moving it can affect P&L.
        changed = self.adj.copy()
        changed.loc[first.trade_date:, "A"] *= 1.7
        changed.loc[first.first_return:, "B"] *= 1.3
        altered = run_study(changed, changed, self.volume, self.sectors, **self.params)
        reference = run_study(self.adj, self.adj, self.volume, self.sectors, **self.params)
        pd.testing.assert_frame_equal(reference["weights"].loc[first.trade_date],
                                      altered["weights"].loc[first.trade_date])
        pd.testing.assert_series_equal(reference["sleeve_weights"].loc[first.trade_date],
                                        altered["sleeve_weights"].loc[first.trade_date])
        self.assertNotAlmostEqual(reference["gross"].iloc[0, 2], altered["gross"].iloc[0, 2])
        self.assertEqual(before["net"].index.tolist(), dates[14:].tolist())

    def test_buy_and_hold_round_trip_and_turnover(self):
        out = self.study(fee_bps=10)
        first, second = out["folds"].iloc[0], out["folds"].iloc[1]
        asset_growth = self.adj.loc[first.last_return] / self.adj.loc[first.trade_date]
        w1 = out["weights"].loc[(first.trade_date, STRATEGIES[0])]
        w2 = out["weights"].loc[(second.trade_date, STRATEGIES[0])]
        total_growth = w1 @ asset_growth
        drifted = w1 * asset_growth / total_growth
        self.assertAlmostEqual((1 + out["gross"].loc[first.first_return:first.last_return]
                                [STRATEGIES[0]]).prod(), total_growth)
        self.assertAlmostEqual(out["turnover"].loc[second.first_return, STRATEGIES[0]],
                               0.5 * (w2 - drifted).abs().sum())
        np.testing.assert_allclose(out["turnover"].iloc[0], 1)
        np.testing.assert_allclose(out["turnover"].drop(out["folds"].first_return), 0)
        np.testing.assert_allclose(1 + out["net"].iloc[0], (1 + out["gross"].iloc[0]) * 0.999)
        pd.testing.assert_frame_equal(out["net"], apply_costs(out["gross"], out["turnover"], 10))
        np.testing.assert_array_less(1e-12 + (1 + self.study(fee_bps=30)["net"]).prod(),
                                     (1 + out["net"]).prod())
        pd.testing.assert_frame_equal(self.study(fee_bps=0)["net"], out["gross"])

    def test_holdings_labels_and_benchmark(self):
        out = self.study()
        self.assertTrue((out["weights"] >= 0).all().all())
        np.testing.assert_allclose(out["weights"].sum(axis=1), 1)
        np.testing.assert_allclose(out["sleeve_weights"].sum(axis=1), 1)
        selected = out["selections"]
        self.assertEqual(set(selected.screen), set(SCREENS))
        self.assertTrue(selected.groupby(["trade_date", "screen"]).size().eq(3).all())
        np.testing.assert_allclose(selected.groupby(["trade_date", "screen"]).weight.sum(), 1)
        first = out["folds"].iloc[0]
        first_selections = selected[selected.trade_date == first.trade_date]
        leader_sectors = first_selections.loc[first_selections.screen == "Sector leaders",
                                              "ticker"].map(self.sectors)
        self.assertEqual(leader_sectors.nunique(), 3)
        ticker_count = first_selections.ticker.value_counts().reindex(self.adj.columns, fill_value=0)
        matched = out["weights"].loc[(first.trade_date, "Matched equal weight")]
        np.testing.assert_allclose(matched, ticker_count / (3 * len(SCREENS)))
        np.testing.assert_allclose(out["weights"].xs("Universe equal weight", level="strategy"),
                                   1 / self.adj.shape[1])
        pd.testing.assert_frame_equal(out["weights"], self.study()["weights"])

    def test_single_pick_constant_and_input_checks(self):
        flat = self.adj * 0 + 100
        out = run_study(flat, flat, self.volume, self.sectors, **(self.params | {"picks": 1}))
        np.testing.assert_allclose(out["gross"], 0, atol=1e-14)
        np.testing.assert_allclose(out["sleeve_weights"], 0.25)
        with self.assertRaises(ValueError):
            self.study(picks=99)
        with self.assertRaises(ValueError):
            run_study(self.adj, self.raw.iloc[::-1], self.volume, self.sectors, **self.params)

    def test_liquidity_screen_uses_dollars_and_only_pretrade_observations(self):
        raw = self.raw * 0 + 1
        volume = self.volume * 0 + 100
        raw["B"] = 500
        volume["A"] = 1000
        # From the first trade close onward F is the most liquid stock.
        volume.loc[volume.index[13]:, "F"] = 1000000
        out = run_study(self.adj, raw, volume, self.sectors, **(self.params | {"picks": 1}))
        liquidity = out["selections"].query("screen == 'Liquidity'")
        self.assertEqual(liquidity["ticker"].iloc[:2].tolist(), ["B", "F"])
        first = out["folds"].iloc[0]
        leaders = out["selections"].query("screen == 'Sector leaders'")
        sectors = leaders.loc[leaders.trade_date == first.trade_date, "ticker"].map(self.sectors)
        self.assertCountEqual(sectors, set(self.sectors.values()))

    def test_metrics_include_first_loss_and_full_sample_downside(self):
        r = pd.DataFrame({"a": [-0.1, 0.01, 0.02, 0.05]})
        stats = performance(r).loc["a"]
        self.assertAlmostEqual(stats["Max drawdown"], -0.10)
        self.assertAlmostEqual(stats["Sortino"], r.a.mean() / np.sqrt(0.1 ** 2 / 4) * np.sqrt(252))
        self.assertAlmostEqual(stats["VaR 95% (1d)"], -r.a.quantile(0.05))
        self.assertAlmostEqual(stats["ES 95% (1d)"], 0.10)
        self.assertAlmostEqual(stats["CAGR"], (1 + r.a).prod() ** (252 / 4) - 1)
        self.assertTrue(np.isnan(performance(pd.DataFrame({"b": [0.01] * 4})).loc["b", "Sortino"]))

    def test_sequential_weighting_check_matches_fitted_targets_and_drift(self):
        out = self.study(fee_bps=10)
        panel = out["weighting_check"]
        self.assertEqual(tuple(panel.columns), WEIGHTING_CASES)
        for column, strategy in ((0, STRATEGIES[1]), (3, STRATEGIES[0])):
            pd.testing.assert_series_equal(panel.iloc[:, column], out["net"][strategy],
                                           check_names=False)
        previous = np.zeros((2, self.adj.shape[1]))
        for fold in out["folds"].itertuples():
            selected = out["selections"].query("trade_date == @fold.trade_date")
            selected = selected.pivot(index="screen", columns="ticker", values="weight")
            selected = selected.reindex(index=SCREENS, columns=self.adj.columns)
            membership = selected.notna().astype(float)
            equipicked = membership.div(membership.sum(axis=1), axis=0)
            budget = out["sleeve_weights"].loc[fold.trade_date]
            targets = np.array([selected.fillna(0).mean(axis=0), budget @ equipicked])
            turnover = 0.5 * (np.abs(targets - previous).sum(axis=1)
                              + np.abs(targets.sum(axis=1) - previous.sum(axis=1)))
            growth = self.adj.loc[fold.first_return:fold.last_return] / self.adj.loc[fold.trade_date]
            account = growth.to_numpy() @ targets.T
            actual = (1 + panel.loc[fold.first_return:fold.last_return].iloc[:, [1, 2]]).cumprod()
            np.testing.assert_allclose(actual, account * (1 - 0.001 * turnover))
            previous = targets * growth.iloc[-1].to_numpy() / account[-1, :, None]


if __name__ == "__main__":
    unittest.main()
