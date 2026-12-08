"""Corrected RNN vs LSTM portfolio study (post-assessment portfolio extension).

Usage (from the repository root):
    python scripts/run_study.py --download        # first run: fetch prices with yfinance
    python scripts/run_study.py                   # later runs: use data/log_returns.csv
    python scripts/run_study.py --seeds 1 2 --epochs 5   # quick smoke test

Educational research code. It is not a trading system and nothing here is investment advice.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_study import data as D  # noqa: E402
from portfolio_study import portfolio as P  # noqa: E402

REGIMES = {
    "COVID crash (19 Feb-23 Mar 2020)": ("2020-02-19", "2020-03-23"),
    "2022 rate-rise drawdown (3 Jan-12 Oct 2022)": ("2022-01-03", "2022-10-12"),
    "Full test period (2020-2025)": ("2020-01-01", "2025-12-31"),
}
COSTS_BPS = [0, 5, 10]
NOISE = [0.0, 0.25, 0.5, 1.0]


def weight_rules(scores: np.ndarray) -> dict[str, np.ndarray]:
    """Two portfolio rules applied identically to every forecast or signal.

    * coursework_rule: softmax(10 * forecast). Forecasts are ~1e-3, so this is
      almost exactly equal-weight. Kept to reproduce the original design.
    * zscore_rule: softmax of the forecasts standardised across assets each day,
      so that the ranking of the forecasts actually changes the weights.
    """
    z = (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-12)
    return {"coursework_rule": P.softmax_weights(scores, beta=10.0),
            "zscore_rule": P.softmax_weights(z, beta=1.0)}


def evaluate(name, weights, R, dates, rows, extra=None):
    for cost in COSTS_BPS:
        pr = P.portfolio_returns(weights, R, cost_bps=cost)
        for regime, (a, b) in REGIMES.items():
            m = P.period_mask(dates, a, b)
            perf = P.performance(pr[m], weights[m], R[m])
            rows.append({"strategy": name, "cost_bps": cost, "period": regime, **perf, **(extra or {})})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    out = Path(args.out); (out / "tables").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True)
    data_path = ROOT / "data" / "log_returns.csv"
    ret = D.download_log_returns(data_path) if args.download else D.load_log_returns(data_path)
    ret = ret[D.ASSETS] if set(D.ASSETS) <= set(ret.columns) else ret
    feats, target, earn = D.build_features(ret)
    S, scaler = D.make_splits(feats, target, earn)
    test = S["test"]
    R = P.log_to_simple(test.y.astype(float))          # realised simple returns of each asset
    train_mean = S["train"].y.mean(axis=0)
    info = {k: {"n": int(len(v.y)), "first_target_date": str(v.dates[0].date()),
                "last_target_date": str(v.dates[-1].date())} for k, v in S.items()}
    print(json.dumps(info, indent=1))

    rows, frows, nrows = [], [], []
    m = R.shape[1]
    # ---- Benchmarks --------------------------------------------------------
    evaluate("equal_weight", np.full_like(R, 1.0 / m), R, test.dates, rows)
    spx = np.zeros_like(R); spx[:, list(ret.columns).index("^GSPC")] = 1.0
    evaluate("sp500_only", spx, R, test.dates, rows)
    for rule, w in weight_rules(test.trailing_mean5).items():
        evaluate(f"momentum_5d [{rule}]", w, R, test.dates, rows)
    frows.append({"strategy": "momentum_5d", "seed": None,
                  **P.forecast_metrics(test.y, test.trailing_mean5, train_mean)})

    # ---- Models across seeds ----------------------------------------------
    from portfolio_study.models import fit_model, predict
    rng = np.random.default_rng(2025)
    noise = rng.standard_normal(test.X.shape).astype("float32")   # same noise draw for every model
    wealth = {}
    for kind in ["rnn", "lstm"]:
        for seed in args.seeds:
            t0 = time.time()
            model, hist = fit_model(kind, S["train"], S["val"], seed=seed, epochs=args.epochs)
            pred = predict(model, test.X)
            frows.append({"strategy": kind, "seed": seed, "epochs_trained": len(hist["loss"]),
                          "best_val_loss": float(np.min(hist["val_loss"])),
                          **P.forecast_metrics(test.y, pred, train_mean)})
            rules = weight_rules(pred)
            for rule, w in rules.items():
                evaluate(f"{kind} [{rule}]", w, R, test.dates, rows, {"seed": seed})
                wealth.setdefault(f"{kind} [{rule}]", []).append(np.cumprod(1 + P.portfolio_returns(w, R, 5)))
            for a in NOISE:
                pn = predict(model, test.X + a * noise) if a > 0 else pred
                for rule, wn in weight_rules(pn).items():
                    pr = P.portfolio_returns(wn, R, cost_bps=5)
                    nrows.append({"model": kind, "seed": seed, "alpha_sd": a, "rule": rule,
                                  "mean_weight_change_L1": np.abs(wn - rules[rule]).sum(axis=1).mean(),
                                  "sharpe_annualised_5bps": P.performance(pr)["sharpe_annualised"],
                                  "r2_oos_vs_zero": P.forecast_metrics(test.y, pn, train_mean)["r2_oos_vs_zero"]})
            print(f"{kind} seed {seed}: {len(hist['loss'])} epochs, {time.time() - t0:.0f}s", flush=True)

    perf = pd.DataFrame(rows); fc = pd.DataFrame(frows); nz = pd.DataFrame(nrows)
    perf.to_csv(out / "tables" / "portfolio_performance_all_runs.csv", index=False)
    fc.to_csv(out / "tables" / "forecast_metrics.csv", index=False)
    nz.to_csv(out / "tables" / "noise_robustness.csv", index=False)
    summary = (perf.groupby(["strategy", "cost_bps", "period"])
               .agg(n_runs=("sharpe_annualised", "size"),
                    sharpe_mean=("sharpe_annualised", "mean"), sharpe_sd=("sharpe_annualised", "std"),
                    ann_return_mean=("annualised_return", "mean"), ann_vol_mean=("annualised_volatility", "mean"),
                    max_dd_mean=("max_drawdown", "mean"),
                    traded_notional_mean=("mean_daily_traded_notional", "mean"),
                    turnover_one_way_mean=("mean_daily_turnover_one_way", "mean"))
               .reset_index())
    summary.to_csv(out / "tables" / "portfolio_performance_summary.csv", index=False)
    (out / "tables" / "split_info.json").write_text(json.dumps(info, indent=1))

    # ---- Figures -------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(test.dates, np.cumprod(1 + P.portfolio_returns(np.full_like(R, 1 / m), R, 5)), color="black", lw=2,
            label="Equal weight (5 bps)")
    mw = weight_rules(test.trailing_mean5)["zscore_rule"]
    ax.plot(test.dates, np.cumprod(1 + P.portfolio_returns(mw, R, 5)), color="grey", lw=1.5, ls="--",
            label="5-day momentum, z-score rule (5 bps)")
    for key, col in [("rnn [zscore_rule]", "#d95f02"), ("lstm [zscore_rule]", "#1b9e77")]:
        W = np.vstack(wealth[key])
        ax.fill_between(test.dates, W.min(0), W.max(0), color=col, alpha=0.2)
        ax.plot(test.dates, np.median(W, 0), color=col, label=f"{key.split()[0].upper()} z-score rule, median of {len(W)} seeds")
    ax.set_ylabel("Growth of 1 (net of 5 bps costs)"); ax.legend(fontsize=8); ax.set_title("Test period 2020-2025")
    fig.tight_layout(); fig.savefig(out / "figures" / "cumulative_wealth.png", dpi=160); plt.close(fig)

    s = summary[(summary.period.str.startswith("Full")) & (summary.strategy.str.contains("zscore|equal|sp500"))]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, cost in enumerate(COSTS_BPS):
        sc = s[s.cost_bps == cost].sort_values("strategy")
        ax.errorbar(np.arange(len(sc)) + (i - 1) * 0.2, sc.sharpe_mean, yerr=sc.sharpe_sd.fillna(0), fmt="o",
                    capsize=3, label=f"{cost} bps")
    ax.set_xticks(np.arange(len(sc))); ax.set_xticklabels(sc.strategy, rotation=20, ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("Annualised Sharpe (mean ± sd over seeds)")
    ax.legend(title="Cost"); ax.set_title("Sharpe ratio by strategy and transaction cost")
    fig.tight_layout(); fig.savefig(out / "figures" / "sharpe_by_cost.png", dpi=160); plt.close(fig)

    g = nz[nz.rule == "zscore_rule"].groupby(["model", "alpha_sd"]).agg(
        w=("mean_weight_change_L1", "mean"), wsd=("mean_weight_change_L1", "std"),
        sh=("sharpe_annualised_5bps", "mean"), shsd=("sharpe_annualised_5bps", "std")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for kind, col in [("rnn", "#d95f02"), ("lstm", "#1b9e77")]:
        q = g[g.model == kind]
        axes[0].errorbar(q.alpha_sd, q.w, yerr=q.wsd, marker="o", color=col, capsize=3, label=kind.upper())
        axes[1].errorbar(q.alpha_sd, q.sh, yerr=q.shsd, marker="o", color=col, capsize=3, label=kind.upper())
    axes[0].set(xlabel="Input noise (multiples of each feature's training SD)",
                ylabel="Mean L1 change in daily weights", title="Weight stability under noise")
    axes[1].set(xlabel="Input noise (multiples of each feature's training SD)",
                ylabel="Annualised Sharpe (5 bps)", title="Performance under noise")
    for a in axes: a.legend()
    fig.tight_layout(); fig.savefig(out / "figures" / "noise_robustness.png", dpi=160); plt.close(fig)
    print(summary[summary.period.str.startswith("Full") & (summary.cost_bps == 5)].to_string(index=False))
    print(fc.groupby("strategy")[["r2_oos_vs_zero", "r2_oos_vs_train_mean", "directional_accuracy"]].agg(["mean", "std"]).to_string())


if __name__ == "__main__":
    main()
