# Data

No market data is stored in this repository.

`python scripts/run_study.py --download` uses [`yfinance`](https://github.com/ranaroussi/yfinance) to fetch daily closes for 10 assets (2005–2025) from Yahoo Finance, and saves daily log returns to `data/log_returns.csv`, which Git ignores. Yahoo Finance data are for personal use under Yahoo's terms, so they are not redistributed here.

Days with a non-positive price are dropped and reported, because their log return is undefined. In this sample that is the WTI crude-oil future on 20 April 2020. Revised Yahoo histories can change the results slightly.
