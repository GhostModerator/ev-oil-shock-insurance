"""
Step 8: tests behind the model choices, plus two extra cases.

  1. Model A lag order and terms: AIC/BIC for 0-6 lagged changes, t-stats, Ljung-Box, ADF unit-root test.
  2. Model B: are crisis parameters different from calm ones? (Chow F-test)
  3. Do Models A and B reproduce the long high-price spells in 2005-2025?
  4. Robustness: rerun the whole pipeline with Model A as AR(3), and without the trend term.
  5. New driver with no car: no trade-in for anyone, the gas car is bought too.

Run from repo root:  python src/step8_model_choice.py      (about 5 minutes; part 4 re-solves all LPs)
Outputs: results/step8_*.csv, results/step8_log.txt
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step4_gas_models as g4          # noqa: E402
import step4_scenarios as s4           # noqa: E402
import step5_model as m                # noqa: E402

warnings.filterwarnings("ignore")
RES = m.RES


def weekly_x():
    g = g4.load_weekly()[g4.FIT_START:"2025-12-31"]
    seas = g4.seasonal(g)
    x = pd.Series(np.log(g).values - seas.reindex(g4.week_of_year(g.index)).values, index=g.index)
    return g, seas, x


# ---------------------------------------------------------------- 1. Model A terms
def check_model_a():
    g, _, x = weekly_x()
    J = g4.fit_jump(g)[2]
    d = pd.DataFrame({"dx": x.diff(), "xl": x.shift(), "t": np.arange(len(x)) / 52}, index=x.index)
    for k in range(1, 9):
        d[f"d{k}"] = d.dx.shift(k)
    d = d.dropna()
    d = d[~d.index.isin(J.index)]                      # jump weeks out, same sample for every lag order
    rows = []
    for P in range(0, 7):
        cols = ["t", "xl"] + [f"d{k}" for k in range(1, P + 1)]
        o = sm.OLS(d.dx, sm.add_constant(d[cols])).fit()
        rows.append({"lagged_changes": P, "level_model": f"AR({P + 1})", "AIC": o.aic, "BIC": o.bic,
                     "t_last_lag": o.tvalues[f"d{P}"] if P else np.nan})
    lags = pd.DataFrame(rows)
    o1 = sm.OLS(d.dx, sm.add_constant(d[["t", "xl", "d1"]])).fit()
    o0 = sm.OLS(d.dx, sm.add_constant(d[["t", "xl"]])).fit()
    lb1 = acorr_ljungbox(o1.resid, lags=[4, 13, 52], return_df=True).lb_pvalue
    lb0 = acorr_ljungbox(o0.resid, lags=[4, 13], return_df=True).lb_pvalue
    adf_w = adfuller(x, regression="ct", autolag="AIC")
    adf_m = adfuller(x.resample("MS").mean(), regression="ct", autolag="AIC")
    terms = pd.DataFrame([
        {"item": "t-stat, momentum phi", "value": o1.tvalues["d1"]},
        {"item": "t-stat, pull-back (x lag)", "value": o1.tvalues["xl"]},
        {"item": "t-stat, trend g", "value": o1.tvalues["t"]},
        {"item": "Ljung-Box p, 4 lags (AR(2))", "value": lb1[4]},
        {"item": "Ljung-Box p, 13 lags (AR(2))", "value": lb1[13]},
        {"item": "Ljung-Box p, 52 lags (AR(2))", "value": lb1[52]},
        {"item": "Ljung-Box p, 4 lags (AR(1), no momentum)", "value": lb0[4]},
        {"item": "ADF stat, weekly (const + trend)", "value": adf_w[0]},
        {"item": "ADF p, weekly", "value": adf_w[1]},
        {"item": "ADF 5% critical value, weekly", "value": adf_w[4]["5%"]},
        {"item": "ADF p, monthly", "value": adf_m[1]},
    ])
    lags.to_csv(os.path.join(RES, "step8_lag_order.csv"), index=False)
    terms.to_csv(os.path.join(RES, "step8_model_a_tests.csv"), index=False)
    print(lags.round(2).to_string(index=False))
    print(terms.round(3).to_string(index=False))


# ---------------------------------------------------------------- 2. Model B regimes
def check_regimes():
    g = weekly_x()[0]
    mth, xm, _ = g4.monthly_x(g)
    t = np.arange(len(xm)) / 12
    tr = np.polyfit(t, xm.values, 1)
    d = pd.DataFrame({"x": xm.values}, index=mth.index)
    d["gap"] = d.x - np.polyval(tr, t)
    d["dx"], d["gl"] = d.x.diff(), d.gap.shift()
    d["dl"], d["dl2"] = d.dx.shift(), d.dx.shift(2)
    d["crisis"] = False
    for a, b, _ in g4.CRISES:
        d.loc[a:b, "crisis"] = True
    d = d.dropna()
    X = sm.add_constant(d[["gl", "dl"]])
    c = d.crisis.values
    pooled = sm.OLS(d.dx, X).fit()
    calm, crisis = (sm.OLS(d.dx[msk], X[msk]).fit() for msk in (~c, c))
    k, n = X.shape[1], len(d)
    F = ((pooled.ssr - calm.ssr - crisis.ssr) / k) / ((calm.ssr + crisis.ssr) / (n - 2 * k))
    calm2 = sm.OLS(d.dx[~c], sm.add_constant(d.loc[~c, ["gl", "dl", "dl2"]])).fit()
    out = pd.DataFrame([
        {"item": "crisis months", "value": int(c.sum())},
        {"item": "Chow F (calm vs crisis coefficients)", "value": F},
        {"item": "Chow p", "value": 1 - stats.f.cdf(F, k, n - 2 * k)},
        {"item": "crisis t-stat, a", "value": crisis.tvalues["const"]},
        {"item": "crisis t-stat, b", "value": crisis.tvalues["gl"]},
        {"item": "calm t-stat, b", "value": calm.tvalues["gl"]},
        {"item": "calm t-stat, second lag (if added)", "value": calm2.tvalues["dl2"]},
        {"item": "calm Ljung-Box p, 12 lags", "value": acorr_ljungbox(calm.resid, lags=[12], return_df=True).lb_pvalue.iloc[0]},
    ])
    out.to_csv(os.path.join(RES, "step8_regime_test.csv"), index=False)
    print(out.round(3).to_string(index=False))


# ---------------------------------------------------------------- 3. high-price spells
def spells(gap, thr):
    above = gap > thr
    longest = cur = 0
    for a in above:
        cur = cur + 1 if a else 0
        longest = max(longest, cur)
    return above.mean(), longest


def check_spells(n=2000):
    g = weekly_x()[0]
    _, xm, seas = g4.monthly_x(g)
    t = np.arange(len(xm)) / 12
    tr = np.polyfit(t, xm.values, 1)
    hist_gap = xm.values - np.polyval(tr, t)
    T = len(hist_gap)
    pA, sA, _ = g4.fit_jump(g)
    pB, sB = g4.fit_regime(g)
    simA = g4.simulate_jump({**pA, "t_end": 0.0}, sA, g.iloc[1], g.index[1], T * 52 // 12 + 8, n,
                            seed=5).resample("MS").mean().iloc[:T]
    simB = g4.simulate_regime({**pB, "t_end": 0.0}, sB, g.iloc[:60].resample("MS").mean().iloc[:2], T, n, seed=6)[0]

    def gaps(sim):
        lx = np.log(sim.values) - seas.reindex(sim.index.month).values[:, None]
        return lx - (tr[1] + tr[0] * np.arange(lx.shape[0])[:, None] / 12)

    rows = []
    for thr in (0.15, 0.20):
        h = spells(hist_gap, thr)
        for name, sim in (("A", simA), ("B", simB)):
            G = gaps(sim)
            st = np.array([spells(G[:, i], thr) for i in range(G.shape[1])])
            rows.append({"threshold_above_trend": thr, "model": name, "hist_share_months": h[0],
                         "sim_share_median": np.median(st[:, 0]), "hist_longest_spell": h[1],
                         "sim_longest_median": np.median(st[:, 1]), "p_sim_longest_ge_hist": (st[:, 1] >= h[1]).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "step8_spells.csv"), index=False)
    print(out.round(3).to_string(index=False))


# ---------------------------------------------------------------- 4. robustness of Model A
def fit_a(g, lags=1, trend=True, z=3.0):
    """Model A with any number of lagged changes, with or without the trend term (same robust jump filter)."""
    seas = g4.seasonal(g)
    x = np.log(g) - seas.reindex(g4.week_of_year(g.index)).values
    d = pd.DataFrame({"x": x.values, "t": np.arange(len(x)) / 52}, index=g.index)
    d["dx"], d["xl"] = d.x.diff(), d.x.shift()
    cols = (["t"] if trend else []) + ["xl"]
    for k in range(1, lags + 1):
        d[f"d{k}"] = d.dx.shift(k)
        cols.append(f"d{k}")
    d = d.dropna()
    X = sm.add_constant(d[cols])
    jump = np.zeros(len(d), bool)
    for _ in range(30):
        o = sm.OLS(d.dx[~jump], X[~jump]).fit()
        e = d.dx - o.predict(X)
        s = 1.4826 * np.median(np.abs(e - np.median(e)))
        new = (np.abs(e) > z * s).values
        if (new == jump).all():
            break
        jump = new
    J = e[jump]
    up, dn = J[J > 0], J[J < 0]
    p = dict(c=o.params["const"], g=o.params.get("t", 0.0), kappa=-o.params["xl"],
             phis=[o.params[f"d{k}"] for k in range(1, lags + 1)], sigma=s,
             p_up=len(up) / len(d), mu_up=up.mean(), sd_up=up.std(ddof=0),
             p_down=len(dn) / len(d), mu_down=dn.mean(), sd_down=dn.std(ddof=0), t_end=d.t.iloc[-1])
    return p, seas, pd.Series(x.values, index=g.index)


def sim_a(p, seas, x, start_date, weeks, n, seed):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date + pd.Timedelta(days=7), periods=weeks, freq="7D")
    s = seas.reindex(g4.week_of_year(dates)).values
    xx = np.full(n, x.iloc[-1])
    hist = [np.full(n, x.diff().iloc[-k]) for k in range(1, len(p["phis"]) + 1)]
    out = np.empty((n, weeks))
    for k in range(weeks):
        t = p["t_end"] + (k + 1) / 52
        u = rng.random(n)
        jmp = np.where(u < p["p_up"], rng.normal(p["mu_up"], p["sd_up"], n),
                       np.where(u < p["p_up"] + p["p_down"], rng.normal(p["mu_down"], p["sd_down"], n), 0.0))
        dx = (p["c"] + p["g"] * t - p["kappa"] * xx + sum(ph * h for ph, h in zip(p["phis"], hist))
              + p["sigma"] * rng.standard_normal(n) + jmp)
        xx = xx + dx
        hist = [dx] + hist[:-1]
        out[:, k] = np.exp(xx + s[k])
    return pd.DataFrame(out.T, index=dates)


def summarize(res, label):
    rows = []
    for t, d in res.groupby("type"):
        a = d[d.lam == 0].set_index("car")
        b = d[d.lam == 1].set_index("car")
        rows.append({"case": label, "type": t, "best_lam0": a.objective.idxmin(), "best_lam1": b.objective.idxmin(),
                     "hybrid_gain_mean": a.mean_loss.keep_gas - a.mean_loss.hybrid,
                     "hybrid_cvar_reduction": b.cvar_loss.keep_gas - b.cvar_loss.hybrid,
                     "ev_vs_hybrid_mean": a.mean_loss.hybrid - a.mean_loss.ev})
    return rows


def check_robustness():
    g, e, mm = s4.monthly_inputs()
    links, seas_e, seas_r = s4.fit_links(g, e, mm)
    fit = g4.load_weekly()[g4.FIT_START:"2025-12-31"]
    rows = []
    for label, lags, trend in (("Model A as used: AR(2) + trend", 1, True), ("AR(3) + trend", 2, True),
                               ("AR(2), no trend", 1, False)):
        p, seas, x = fit_a(fit, lags, trend)
        gas = sim_a(p, seas, x, fit.index[-1], s4.MONTHS * 52 // 12 + 2, s4.N_PATHS, 11).resample("MS").mean().iloc[:s4.MONTHS]
        elec, rev = s4.simulate_joint(gas, links, seas_e, seas_r, None, seed=13)
        reps, prob = s4.reduce(gas.values, elec, rev, s4.N_SCEN, seed=14)
        sc = {"gas": gas.values[:, reps].T, "elec": elec[:, reps].T, "rev": rev[:, reps].T, "prob": prob}
        avg = gas.values.mean(0)
        print(f"  {label}: 4-yr avg gas mean ${avg.mean():.2f}, p90 ${np.quantile(avg, .9):.2f}", flush=True)
        res = m.run("A_spike", lambdas=[0.0, 1.0], verbose=False, sc=sc)[0]
        rows += [dict(r, avg_gas=avg.mean()) for r in summarize(res, label)]
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "step8_robustness.csv"), index=False)
    print(out.round(0).to_string(index=False))


# ---------------------------------------------------------------- 5. new driver
def check_new_driver():
    rows = []
    for label, case in (("owns a gas car (base)", {}),
                        ("new driver, $13k gas car, loan", {"trade_in": 0, "gas_buy": 13000, "gas_buy_mode": "loan"}),
                        ("new driver, $8k gas car, loan", {"trade_in": 0, "gas_buy": 8000, "gas_buy_mode": "loan"}),
                        ("new driver, $8k gas car, cash", {"trade_in": 0, "gas_buy": 8000, "gas_buy_mode": "cash"})):
        res = m.run("A_spike", case=case, lambdas=[0.0, 1.0], verbose=False)[0]
        rows += summarize(res, label)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "step8_new_driver.csv"), index=False)
    print(out.round(0).to_string(index=False))


def main():
    print("1. Model A: lag order, terms, unit root")
    check_model_a()
    print("\n2. Model B: calm vs crisis coefficients")
    check_regimes()
    print("\n3. Long high-price spells, 2005-2025 vs simulated")
    check_spells()
    print("\n4. Robustness of Model A (full pipeline)")
    check_robustness()
    print("\n5. New driver with no car")
    check_new_driver()


if __name__ == "__main__":
    main()
