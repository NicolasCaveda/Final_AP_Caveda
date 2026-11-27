"""
forecasting/03_figuras.py
Figuras del experimento de forecasting (requiere 01 y 02).
Salidas en forecasting/figuras/

Uso:  py forecasting/03_figuras.py
"""
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

AQUI = Path(__file__).resolve().parent
FIG = AQUI / "figuras"
FIG.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams.update({"savefig.dpi": 150, "savefig.bbox": "tight"})

r = pd.read_csv(AQUI / "resultados" / "predicciones_backtest.csv")
p = pd.read_parquet(AQUI / "data" / "panel.parquet")
EVENTOS = {"2018-05": "Corrida", "2019-08": "PASO", "2020-03": "ASPO", "2020-07": "Ley"}


def eventos(ax):
    for m, t in EVENTOS.items():
        x = pd.Period(m, "M").to_timestamp()
        ax.axvline(x, color="grey", ls="--", lw=1)
        ax.text(x, 0.98, " " + t, transform=ax.get_xaxis_transform(), va="top", fontsize=8, color="dimgrey")


# 1) CABA: nivel real y pronósticos a 3 y 6 meses
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
caba = p[p["zona"] == "CABA"].assign(f=lambda d: pd.PeriodIndex(d["mes"], freq="M").to_timestamp())
for ax, h in zip(axes, [3, 6]):
    ax.plot(caba["f"], np.exp(caba["nivel"]), color="black", lw=2, label="Real (mediana $/m²)")
    sub = r[(r["zona"] == "CABA") & (r["h"] == h)]
    for modelo, col in [("Ingenuo (último mes)", "#8C8C8C"), ("LightGBM | serie + régimen + inflación", "#C44E52"),
                        ("Combinación (ingenuo + LightGBM inflación)", "#4C72B0")]:
        for etapa, ls, sufijo in [("backtest", "-", ""), ("test", ":", None)]:
            s = sub[(sub["modelo"] == modelo) & (sub["etapa"] == etapa)]
            ax.plot(pd.PeriodIndex(s["mes_objetivo"], freq="M").to_timestamp(), np.exp(s["pred"]),
                    marker="o", ms=3, lw=1.3, ls=ls, color=col,
                    label=modelo.replace(" | ", ": ") if sufijo is not None else None)
    eventos(ax)
    ax.axvspan(pd.Timestamp("2020-12-15"), pd.Timestamp("2021-04-15"), color="grey", alpha=.12)
    ax.text(pd.Timestamp("2021-01-01"), 0.04, "test\n(modelo fijo,\nlínea punteada)", transform=ax.get_xaxis_transform(),
            fontsize=7, color="dimgrey")
    ax.set_title(f"CABA: pronóstico a {h} meses (cada punto = pronóstico hecho {h} meses antes)")
    ax.set_ylabel("$/m² real (pesos abr-2021)")
axes[0].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.savefig(FIG / "f1_caba_pronostico_vs_real.png"); plt.close()

# 2) MAE por horizonte, antes y después del ASPO (barrios + CABA)
clave = {"Ingenuo (último mes)": "#8C8C8C", "LightGBM | serie propia": "#DD8452",
         "LightGBM | serie + régimen + inflación": "#C44E52", "Combinación (ingenuo + LightGBM inflación)": "#4C72B0"}
r["periodo"] = np.where(r["mes_objetivo"] < "2020-03", "Mes pronosticado antes del ASPO (régimen estable)",
                        "Mes pronosticado desde el ASPO (quiebres: pandemia y ley)")
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), sharey=True)
for ax, (per, g) in zip(axes, r[r["modelo"].isin(clave) & (r["etapa"] == "backtest")].groupby("periodo", sort=False)):
    t = g.groupby(["h", "modelo"])["error"].apply(lambda e: e.abs().mean()).unstack()[list(clave)]
    t.plot.bar(ax=ax, color=list(clave.values()), rot=0, width=.8, legend=False)
    ax.set_title(per, fontsize=10); ax.set_xlabel("horizonte (meses)"); ax.set_ylabel("MAE (% del nivel)")
axes[1].legend([k.replace(" | ", ": ") for k in clave], fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "f2_error_por_horizonte_y_periodo.png"); plt.close()

# 3) Qué usa el modelo a 3 meses (entrenado con todos los targets hasta dic-2020, sólo descriptivo)
import importlib.util
spec = importlib.util.spec_from_file_location("bt", AQUI / "02_backtest.py")
bt = importlib.util.module_from_spec(spec); spec.loader.exec_module(bt)
cols = bt.SETS["serie + régimen + inflación"]
d = p.sort_values(["zona", "mes"]).copy()
d["y"] = d.groupby("zona")["nivel"].shift(-3) - d["ma3"]
d = d.dropna(subset=["y", "ma3"])
d = d[pd.PeriodIndex(d["mes"], freq="M") + 3 <= bt.FIN_BACKTEST]
m = bt.modelo_lgbm().fit(d[cols], d["y"])          # misma configuración que en 02_backtest.py
imp = pd.Series(m.booster_.feature_importance("gain"), index=cols)
imp = (imp / imp.sum() * 100).sort_values()
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(imp.index, imp.values, color=["#C44E52" if c.startswith(("infl", "acel")) else "#4C72B0" for c in imp.index])
ax.set_xlabel("% de la ganancia"); ax.set_title("Pronóstico a 3 meses: importancia (rojo = inflación rezagada)")
plt.savefig(FIG / "f3_importancia_h3.png"); plt.close()
imp.sort_values(ascending=False).rename("ganancia_%").to_csv(AQUI / "resultados" / "importancia_h3.csv")
print("Figuras en forecasting/figuras/. Top features h=3:\n", imp.sort_values(ascending=False).head(8).round(1).to_string())
