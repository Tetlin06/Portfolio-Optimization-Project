# Does optimizing the weights improve a stock portfolio?

**[Open the executed Jupyter notebook](Pricing%20_Project.ipynb)** · [Backtest code](analysis.py) · [Data inputs](data_inputs.py) · [Tests](tests/)

A portfolio manager can pick the right stocks and still give too much weight to the wrong ones. This Python study asks how much the weighting rule matters when two portfolios buy the same stocks on the same dates.

In the saved run, **USD 100 grew to USD 177.20 in the optimized blend and USD 220.92 with matched equal weighting**. The optimized blend finished ahead in 3 of 14 holding periods and had a larger maximum drawdown. These are hypothetical backtest results on a fixed set of 24 surviving US stocks. They do not establish that either rule will win in another period.

![Growth of a hypothetical 100-dollar investment and drawdowns for three portfolios from June 2023 through December 2026](assets/walk-forward.png)

## What the notebook compares

The four stock screens select liquid names by traded dollar volume, recent momentum winners, low-volatility stocks and one momentum leader per sector. Every 63 trading sessions, each model gets 126 prior daily returns. The trade occurs at the next close. The following session supplies the first return. Positions drift until the next rebalance.

| Portfolio | How it invests |
| --- | --- |
| Optimized blend | Within each screen, keep the best estimated Sharpe ratio among equal weighting and 1,500 seeded random long-only allocations. Give lower-volatility sleeves more capital. |
| Matched equal weight | Use the identical screen selections. Allocate a quarter to each screen and split each quarter evenly across its stocks. |
| Universe equal weight | Hold all 24 stocks in equal amounts at each rebalance. |

The notebook separates the stock and sleeve weighting decisions, shows the final holdings, and repeats the comparison at trading costs from 0 to 50 basis points. A final sizing example shows how three account sizes affect whole shares and residual cash.

## Data and assumptions

The public preview uses daily Yahoo Finance observations from December 5, 2022 through December 2, 2026. After training and the execution lag, 874 daily returns remain for evaluation. The panel spans eight sectors and does not reconstruct historical index membership. Sector assignments are held fixed. The study uses adjusted closes for returns, and the vendor's closing price and reported share volume for its liquidity screen.

The default cost is 10 basis points per unit of one-way turnover, with initial deployment from cash included. The annual risk-free rate is held at zero for this comparison. Returns exclude taxes, and execution at the close assumes orders can be filled without additional market impact. Historical one-day VaR and expected shortfall are reported in daily loss units.

## Run it

Use Python 3.12. From the downloaded or cloned repository, run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name python3 --display-name "Portfolio study"
jupyter notebook "Pricing _Project.ipynb"
```

Select **Portfolio study** and run all cells. The settings at the top control the data cutoff, training and holding periods, candidate count, fees and random seed.

- **Reproduce the saved period.** Leave `MODE="live"` and the exclusive cutoff at `2026-12-03`. Live runs request adjusted close, close and volume using [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html). Historical adjustments can change when the provider revises its data.
- **Refresh the period.** Set `AS_OF = None` in the first cell to use the four years preceding today's New York date. The notebook prints the actual last session and rejects incomplete data.
- **Run offline.** Set `MODE = "demo"` in the first cell. This generates clearly labeled, deterministic fictional prices and volumes. A live download failure never silently substitutes the demo.

Run the tests with `python -m unittest discover -s tests -v`. The repository includes aggregate results and figures. Raw vendor quotes are retrieved locally and are not distributed here. See the [provider usage note](https://ranaroussi.github.io/yfinance/).

This revision builds on the [original 2024 notebook](https://github.com/Tetlin06/Portfolio-Optimization-Project/blob/2eed6a43e20bee3daf4f8646139e1ebb24c6121f/Pricing%20_Project.ipynb).
