"""Regression tests for input dates, source labels and fail-closed validation."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import data_inputs as inputs


class DataInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = inputs.load_panel("demo")
        cls.index = cls.demo[0].index
        cls.live_frames = [frame.set_axis(inputs.TICKERS, axis=1) for frame in cls.demo[:3]]

    def test_demo_is_repeatable_and_separate_from_real_symbols(self):
        with patch.object(inputs, "_download", side_effect=AssertionError("network used")):
            second = inputs.load_panel("demo")
        for a, b in zip(self.demo[:3], second[:3]):
            pd.testing.assert_frame_equal(a, b)
        a, raw, vol, sectors, info = self.demo
        self.assertEqual(info["mode"], "demo")
        self.assertIn("synthetic", info["source"].lower())
        self.assertEqual(set(a.columns) & set(inputs.TICKERS), set())
        self.assertEqual(dict(sectors.value_counts()), {s: 3 for s in inputs.SECTOR_GROUPS})
        self.assertFalse(a.equals(raw))
        self.assertTrue((vol > 0).all().all())

    def test_exchange_sessions_and_cutoff(self):
        jan = inputs._sessions(pd.Timestamp("2025-01-07"), pd.Timestamp("2025-01-13"))
        self.assertEqual(list(jan.strftime("%m-%d")), ["01-07", "01-08", "01-10"])
        november = inputs._sessions(pd.Timestamp("2026-11-25"), pd.Timestamp("2026-11-30"))
        self.assertEqual(list(november.strftime("%m-%d")), ["11-25", "11-27"])
        # UTC already shows Monday while it is still Sunday in New York.
        self.assertEqual(inputs._as_date("2026-11-30T01:00:00Z"), pd.Timestamp("2026-11-29"))

    def test_live_download_is_separate_and_keeps_observed_prices(self):
        with patch.dict(os.environ, {"PORTFOLIO_QUOTES_CSV": ""}), patch.object(
            inputs, "_download", return_value=(self.live_frames, "unit-test provider")
        ) as mocked:
            adj, raw, vol, sectors, info = inputs.load_panel("live", self.demo[-1]["as_of"])
        self.assertEqual(info["mode"], "live")
        self.assertEqual(info["last_date"], self.index[-1].date().isoformat())
        self.assertEqual(info["source"], "unit-test provider")
        np.testing.assert_array_equal(adj, self.live_frames[0])
        np.testing.assert_array_equal(raw, self.live_frames[1])
        np.testing.assert_array_equal(vol, self.live_frames[2])
        self.assertEqual(list(sectors.index), list(inputs.TICKERS))
        self.assertEqual(mocked.call_args.args[1], pd.Timestamp(self.demo[-1]["as_of"]))

    def test_any_missing_session_or_stale_end_fails(self):
        symbols = list(inputs.TICKERS)
        for missing_i in [7, -1]:
            cut = [x.drop(index=self.index[missing_i]) for x in self.live_frames]
            with self.subTest(missing_i=missing_i), self.assertRaisesRegex(ValueError, "session coverage"):
                inputs._validate(cut, self.index, symbols)

    def test_missing_symbol_and_invalid_quote_fail(self):
        bad = list(self.live_frames)
        bad[0] = bad[0].drop(columns="AAPL")
        with self.assertRaisesRegex(ValueError, "ticker coverage"):
            inputs._validate(bad, self.index, list(inputs.TICKERS))
        for invalid in (np.nan, np.inf, 0, -1):
            bad = [frame.copy() for frame in self.live_frames]
            bad[2].iat[0, 0] = invalid
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "Volume for AAPL"):
                inputs._validate(bad, self.index, list(inputs.TICKERS))

    def test_private_snapshot_requires_provenance_and_unique_keys(self):
        end = pd.Timestamp("2026-12-03")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quotes.csv"
            text = "Date,Ticker,Adj Close,Close,Volume\n2026-12-02,TEST,2,3,10\n"
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sidecar"):
                inputs._read_snapshot(path, end)
            path.with_suffix(".json").write_text(
                json.dumps({"source": "unit-test provider", "as_of": "2026-12-03"}), encoding="utf-8")
            matrices, source = inputs._read_snapshot(path, end)
            self.assertEqual([f.iat[0, 0] for f in matrices], [2, 3, 10])
            self.assertEqual(source, "unit-test provider")
            with self.assertRaisesRegex(ValueError, "cutoff"):
                inputs._read_snapshot(path, end - pd.Timedelta(days=1))
            path.write_text(text + text.splitlines()[1] + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                inputs._read_snapshot(path, end)


if __name__ == "__main__":
    unittest.main()
