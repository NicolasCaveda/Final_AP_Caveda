"""
forecasting/02_backtest.py
Pronóstico del nivel de alquiler real ($/m², log) de cada zona a h = 1, 3 y 6 meses.

Formulación (pronóstico directo, un modelo por horizonte):
  en el origen m (pronóstico emitido a mitad de m+1, ver 01_panel.py) se predice
      y = nivel(m+h) - ma3(m)      y el pronóstico del nivel es  ma3(m) + y_hat.

Partición alineada con el proyecto principal (por MES OBJETIVO = m+h):
  - Backtesting (selección):  meses objetivo may-2019 a dic-2020. Origen móvil: para cada origen o se
    entrena con los orígenes m <= o - h (sus targets m+h <= o ya se conocían: purga de h meses) y se
    re-entrena en cada origen. Con esto se elige el mejor modelo de cada horizonte.
  - Test: meses objetivo ene-abr 2021. Se entrena UNA vez por horizonte con todos los targets <= dic-2020
    (como el modelo final del proyecto principal) y se aplica con las features de cada origen.
    Pocos targets: 4 meses x 26 zonas por horizonte (h=6 usa orígenes jul-oct 2020).

Modelos: ingenuos (último mes / media 3 meses), tendencia, Ridge y LightGBM con distintos sets de
features, un Ridge parsimonioso (inflación + atraso) y la combinación ingenuo + LightGBM.

Uso:  py forecasting/02_backtest.py      Salidas en forecasting/resultados/
"""
from pathlib import Path
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
AQUI = Path(__file__).resolve().parent
RES = AQUI / "resultados"

HORIZONTES = [1, 3, 6]
PRIMER_OBJETIVO = pd.Period("2019-05", "M")
FIN_BACKTEST = pd.Period("2020-12", "M")      # meses objetivo posteriores = test

PROPIAS = ["d1", "d3", "d6", "d12", "vol6", "rel_caba", "caba_d1", "caba_d3", "caba_d6", "caba_d12",
           "oferta_var", "share_oferta", "es_caba"]
REGIMEN = ["ley_vigente", "aspo"]
INFLACION = ["infl_1m", "infl_3m", "infl_6m", "infl_12m", "infl_24m", "acel_infl"]
DOLAR = ["dol_of_3m", "dol_of_12m", "dol_blue_3m", "dol_blue_12m", "brecha", "tc_real"]
PARSIMONIOSO = ["d3", "d12", "caba_d12", "infl_3m", "infl_12m", "ley_vigente"]

SETS = {
    "serie propia": PROPIAS,
    "serie + régimen": PROPIAS + REGIMEN,
    "serie + régimen + inflación": PROPIAS + REGIMEN + INFLACION,
    "serie + régimen + dólar": PROPIAS + REGIMEN + DOLAR,
    "serie + régimen + inflación + dólar": PROPIAS + REGIMEN + INFLACION + DOLAR,
}
INGENUO = "Ingenuo (último mes)"
COMBINACION = "Combinación (ingenuo + LightGBM inflación)"


def ridge(Xtr, ytr, Xte):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
    return m.fit(Xtr, ytr).predict(Xte)


def modelo_lgbm():
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=15,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                             random_state=42, verbose=-1, n_jobs=4)


def lgbm(Xtr, ytr, Xte):
    return modelo_lgbm().fit(Xtr, ytr).predict(Xte)


def pronosticar(tr, te, h):
    base = te["ma3"].to_numpy()
    preds = {
        INGENUO: te["nivel"].fillna(te["ma3"]).to_numpy(),
        "Ingenuo (media 3 meses)": base,
        "Tendencia 6 meses": base + (te["d6"].fillna(0) / 6 * (h + 1)).to_numpy(),
    }
    for nombre, cols in SETS.items():
        preds[f"Ridge | {nombre}"] = base + ridge(tr[cols], tr["y"], te[cols])
        preds[f"LightGBM | {nombre}"] = base + lgbm(tr[cols], tr["y"], te[cols])
    preds["Ridge parsimonioso (inflación + atraso)"] = base + ridge(tr[PARSIMONIOSO], tr["y"], te[PARSIMONIOSO])
    preds[COMBINACION] = (preds[INGENUO] + preds["LightGBM | serie + régimen + inflación"]) / 2
    return preds


def a_filas(preds, te, h, etapa):
    return [pd.DataFrame({"etapa": etapa, "h": h, "origen": te["mes"].astype(str).to_numpy(),
                          "mes_objetivo": (te["mes"] + h).astype(str).to_numpy(), "zona": te["zona"].to_numpy(),
                          "modelo": k, "real": te["nivel_futuro"].to_numpy(), "pred": v, "se": te["se_futuro"].to_numpy()})
            for k, v in preds.items()]


def main():
    RES.mkdir(exist_ok=True)
    p = pd.read_parquet(AQUI / "data" / "panel.parquet")
    p["mes"] = pd.PeriodIndex(p["mes"], freq="M")
    p = p.sort_values(["zona", "mes"])
    filas = []
    for h in HORIZONTES:
        d = p.copy()
        d["nivel_futuro"] = d.groupby("zona")["nivel"].shift(-h)
        d["se_futuro"] = d.groupby("zona")["se"].shift(-h)
        d["y"] = d["nivel_futuro"] - d["ma3"]
        d = d[d["ma3"].notna()]
        # --- backtesting: orígenes cuyo mes objetivo cae en may-2019 .. dic-2020 ---
        for o in pd.period_range(PRIMER_OBJETIVO - h, FIN_BACKTEST - h, freq="M"):
            tr = d[(d["mes"] <= o - h) & d["y"].notna()]
            te = d[(d["mes"] == o) & d["nivel_futuro"].notna()]
            if len(te):
                filas += a_filas(pronosticar(tr, te, h), te, h, "backtest")
        # --- test: entrenado una vez con targets <= dic-2020, objetivos ene-abr 2021 ---
        tr = d[(d["mes"] <= FIN_BACKTEST - h) & d["y"].notna()]
        te = d[(d["mes"] > FIN_BACKTEST - h) & d["nivel_futuro"].notna()]
        filas += a_filas(pronosticar(tr, te, h), te, h, "test")

    r = pd.concat(filas, ignore_index=True)
    r["error"] = (r["pred"] - r["real"]) * 100          # puntos log ~ %
    r.to_csv(RES / "predicciones_backtest.csv", index=False)

    # Piso de ruido en escala MAE: aunque el modelo acertara el nivel verdadero, el error absoluto esperado
    # contra la mediana observada es E|ruido| = sqrt(2/pi)·se ≈ 0.798·se (se del mes objetivo).
    def resumen(df):
        mae = df["error"].abs().mean()
        piso = (np.sqrt(2 / np.pi) * df["se"]).mean() * 100
        return pd.Series({"MAE (%)": mae, "RMSE (%)": np.sqrt((df["error"] ** 2).mean()),
                          "sesgo (%)": df["error"].mean(), "piso MAE (%)": piso,
                          "MAE / piso": mae / piso, "n": len(df)})

    bt, ts = r[r["etapa"] == "backtest"], r[r["etapa"] == "test"]

    # ---------------- selección en backtesting ----------------
    elegidos = {}
    for alcance, sub in [("CABA", bt[bt["zona"] == "CABA"]), ("barrios", bt[bt["zona"] != "CABA"])]:
        t = sub.groupby(["modelo", "h"]).apply(resumen, include_groups=False).reset_index()
        ref = t[t["modelo"] == INGENUO].set_index("h")["MAE (%)"]
        t["mejora vs ingenuo (%)"] = (1 - t["MAE (%)"] / t["h"].map(ref)) * 100
        t.to_csv(RES / f"backtest_resumen_{alcance}.csv", index=False)
        out = t.pivot(index="modelo", columns="h", values="MAE (%)").add_prefix("MAE h=")
        out = out.join(t.pivot(index="modelo", columns="h", values="mejora vs ingenuo (%)").add_prefix("mejora h="))
        print(f"\n===== BACKTEST {alcance} (objetivos may-19 a dic-20): MAE % y mejora vs ingenuo último mes =====")
        print(out.sort_values("MAE h=3").round(2).to_string())
    todos = bt.groupby(["h", "modelo"])["error"].apply(lambda e: e.abs().mean()).reset_index()
    for h, g in todos.groupby("h"):
        elegidos[h] = g.sort_values("error").iloc[0]["modelo"]
    print("\nModelo elegido por horizonte (menor MAE en backtesting, todas las zonas):", elegidos)

    # Por período (régimen estable vs. quiebres), sólo backtesting
    bt = bt.assign(periodo=np.where(bt["mes_objetivo"] < "2020-03", "antes del ASPO", "ASPO y después"))
    clave = [INGENUO, "Ingenuo (media 3 meses)", "LightGBM | serie propia",
             "LightGBM | serie + régimen + inflación", "Ridge parsimonioso (inflación + atraso)", COMBINACION]
    per = (bt[bt["modelo"].isin(clave)].groupby(["periodo", "h", "modelo"])["error"]
           .apply(lambda e: e.abs().mean()).unstack(["periodo", "h"]).round(2))
    per.to_csv(RES / "backtest_mae_por_periodo.csv")
    print("\nBACKTEST: MAE (%) por período del mes pronosticado:\n", per.to_string())

    # ---------------- test ----------------
    filas_t = []
    for h, modelo in elegidos.items():
        for etiqueta, mod in [("ingenuo (último mes)", INGENUO), (f"elegido: {modelo}", modelo)]:
            for alcance, sub in [("CABA", ts[ts["zona"] == "CABA"]), ("barrios", ts[ts["zona"] != "CABA"])]:
                x = sub[(sub["h"] == h) & (sub["modelo"] == mod)]
                filas_t.append({"h": h, "modelo": etiqueta, "alcance": alcance, **resumen(x).to_dict()})
    tt = pd.DataFrame(filas_t)
    tt.to_csv(RES / "test_resumen.csv", index=False)
    print("\n===== TEST (objetivos ene-abr 2021, sólo modelo elegido vs ingenuo) =====")
    print(tt.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
