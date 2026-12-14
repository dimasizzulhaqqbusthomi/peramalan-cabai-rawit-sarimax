"""Perhitungan manual SARIMAX(p,0,q)(0,0,0)[12] sesuai notebook (OLS dua tahap)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller

START = 6  # sampel bersama mulai observasi ke-7


def tahap1(y, x):
    d = pd.DataFrame({f"Y_lag_{i}": y.shift(i) for i in range(1, 5)})
    d["X_t"] = x
    d = d.dropna()
    fit = sm.OLS(y.loc[d.index], sm.add_constant(d, has_constant="add")).fit()
    return fit.resid.reindex(y.index)


def kandidat(y, x):
    e = tahap1(y, x)
    d = pd.DataFrame({"Y": y, "Y_lag_1": y.shift(1), "Y_lag_2": y.shift(2),
                      "X_t": x, "e_lag_1": e.shift(1), "e_lag_2": e.shift(2)}).iloc[START:]
    models, rows = {}, []
    nomor = 1
    for p in (1, 2):
        for q in (0, 1, 2):
            cols = [f"Y_lag_{i}" for i in range(1, p + 1)] + ["X_t"] + [f"e_lag_{i}" for i in range(1, q + 1)]
            fit = sm.OLS(d["Y"], sm.add_constant(d[cols], has_constant="add")).fit()
            n, k = int(fit.nobs), len(fit.params)
            s2 = float((fit.resid ** 2).sum() / n)
            ll = -n / 2 * (np.log(2 * np.pi) + 1 + np.log(s2))
            models[(p, q)] = fit
            rows.append({
                "Model": f"Model {nomor}",
                "Spesifikasi": f"SARIMAX({p},0,{q})(0,0,0)[12]",
                "p": p,
                "q": q,
                "n": n,
                "k": k,
                "Varians galat": s2,
                "Log-likelihood": ll,
                "AIC": -2 * ll + 2 * (k + 1),
                "BIC": -2 * ll + (k + 1) * np.log(n),
            })
            nomor += 1
    return models, pd.DataFrame(rows)


def ramal(params, y_hist, e_hist, x_future, y_aktual=None):
    """y_aktual diisi: satu langkah. Kosong: multi-langkah (galat depan = 0)."""
    ys, es, out = list(y_hist)[-2:], list(e_hist)[-2:], []
    for t, x in enumerate(x_future):
        yhat = (params["const"] + params.get("Y_lag_1", 0) * ys[-1] + params.get("Y_lag_2", 0) * ys[-2]
                + params["X_t"] * x + params.get("e_lag_1", 0) * es[-1] + params.get("e_lag_2", 0) * es[-2])
        out.append(float(yhat))
        if y_aktual is None:
            ys.append(yhat); es.append(0.0)
        else:
            ys.append(y_aktual[t]); es.append(y_aktual[t] - yhat)
    return np.array(out), es


def metrik(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    err = a - f
    sst = ((a - a.mean()) ** 2).sum()
    nz = a != 0
    return {"MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "MAPE": np.abs(err[nz] / a[nz]).mean() * 100 if nz.any() else np.nan,
            "R2": 1 - (err ** 2).sum() / sst if sst else np.nan,
            "R": np.corrcoef(a, f)[0, 1] if a.std() and f.std() else np.nan}


def diagnostik(res, p, q):
    lag = max(p + q + 1, min(24, len(res) // 3))
    uji = [("Rata-rata residual = 0 (uji-t)", *stats.ttest_1samp(res, 0)[:2])]
    lb = acorr_ljungbox(res, lags=list(range(p + q + 1, lag + 1)), model_df=p + q, return_df=True)
    uji.append((f"Autokorelasi (Ljung-Box, lag {lag})", lb["lb_stat"].iloc[-1], lb["lb_pvalue"].iloc[-1]))
    jb = stats.jarque_bera(res)
    uji.append(("Normalitas (Jarque-Bera)", jb.statistic, jb.pvalue))
    arch = het_arch(res, nlags=2)
    uji.append(("Homoskedastisitas (ARCH-LM)", arch[0], arch[1]))
    t = pd.DataFrame(uji, columns=["Uji", "Statistik", "P-value"])
    # Ljung-Box lolos hanya bila semua lag lolos, sama seperti notebook
    lolos = t["P-value"] > 0.05
    lolos.iloc[1] = bool((lb["lb_pvalue"] > 0.05).all())
    t["Keputusan"] = np.where(lolos, "Terpenuhi", "Tidak terpenuhi")
    return t


def adf(s):
    r = adfuller(s, maxlag=min(12, len(s) // 3), regression="c", autolag="AIC")
    return {"ADF": r[0], "P-value": r[1], "Lag": r[2], "Kritis 5%": r[4]["5%"],
            "Kesimpulan": "Stasioner" if r[0] < r[4]["5%"] else "Belum stasioner"}
