"""
08_evaluacion_test.py
Análisis del desempeño del modelo final en test (para la presentación; no es necesario para replicar el modelo).
  - Comparación con baselines entrenados con los mismos datos (feb-2018 a dic-2020)
  - Error por mes, por segmento (ambientes, moneda, inmueble nuevo vs re-publicado, comuna)
  - Importancia de features
Requiere haber corrido 06 y 07.

Salidas: reports/test/*.csv y reports/figures/test_*.png
Uso:  py src/08_evaluacion_test.py
"""
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelado as M  # noqa: E402

ROOT = M.ROOT
OUT, FIG = ROOT / "reports/test", ROOT / "reports/figures"
sns.set_theme(style="whitegrid")
plt.rcParams.update({"savefig.dpi": 150, "savefig.bbox": "tight"})

df = M.cargar()
art = joblib.load(ROOT / "models/modelo_final.joblib")
pred = pd.read_csv(OUT / "predicciones_test.csv")

tr = df[df["split"].isin(["train", "val"])]
te = df[df["split"] == "test"]
tr, te = M.preparar(tr, te)
te = te.assign(final=np.log(pred["pred_precio_real"].to_numpy()))

# ---------------- comparación con baselines ----------------
comparar = {
    "B0 heurística $/m² barrio": M.fp_heuristica()(tr, te, None),
    "Ridge estructural + temporal": M.fp_ridge()(tr, te, M.BASE),
    "LightGBM sólo estructural": M.fp_lgbm()(tr, te, M.ESTRUCTURALES),
    "LightGBM estructural + temporal (39 f.)": M.fp_lgbm()(tr, te, M.BASE),
    "Modelo final (38 f.)": te["final"].to_numpy(),
}
y = te[M.TARGET].to_numpy()
tabla = pd.DataFrame({k: M.metricas(y, v) for k, v in comparar.items()}).T
tabla.to_csv(OUT / "comparacion_baselines_test.csv")
print("Comparación en test:\n", tabla.round(2).to_string())

# ---------------- error por segmento ----------------
te["ape"] = np.abs(np.exp(te["final"]) - np.exp(y)) / np.exp(y) * 100
te["err_log"] = te["final"] - y
te["inmueble"] = np.where(te["prev_log_precio"].notna(), "re-publicado", "nuevo")
te["amb"] = te["ambientes"].clip(upper=4).map({1: "1", 2: "2", 3: "3", 4: "4+"}).fillna("s/d")
te["moneda_pub"] = np.where(te["publicado_usd"] == 1, "USD", "ARS")
seg = []
for col in ["mes", "amb", "moneda_pub", "inmueble", "comuna"]:
    g = te.groupby(col).agg(n=("ape", "size"), MdAPE=("ape", "median"), MAPE=("ape", "mean"),
                            sesgo=("err_log", lambda s: s.mean() * 100))
    seg.append(g.reset_index().rename(columns={col: "valor"}).assign(segmento=col))
seg = pd.concat(seg)[["segmento", "valor", "n", "MdAPE", "MAPE", "sesgo"]]
seg.to_csv(OUT / "error_por_segmento_test.csv", index=False)
print("\nError por segmento:\n", seg.round(1).to_string(index=False))

# ---------------- importancia ----------------
mod = art["modelo"]
imp = pd.Series(mod.booster_.feature_importance("gain"), index=art["features"])
imp = (imp / imp.sum() * 100).sort_values(ascending=False)
imp.rename("ganancia_%").to_csv(OUT / "importancia_features.csv")

# ---------------- figuras ----------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
s = te.sample(4000, random_state=0)
axes[0].scatter(np.exp(s[M.TARGET]), np.exp(s["final"]), s=4, alpha=.3)
lim = [15000, 600000]
axes[0].plot(lim, lim, color="#C44E52", ls="--"); axes[0].set_xscale("log"); axes[0].set_yscale("log")
axes[0].set_xlim(lim); axes[0].set_ylim(lim)
axes[0].set_xlabel("Alquiler real observado ($ abr-2021, log)"); axes[0].set_ylabel("Predicho")
axes[0].set_title("Test: predicho vs. observado")
top = imp.head(15)[::-1]
axes[1].barh(top.index, top.values, color="#4C72B0")
axes[1].set_xlabel("% de la ganancia total"); axes[1].set_title("Importancia de features (modelo final)")
plt.tight_layout(); plt.savefig(FIG / "test_pred_vs_obs_importancia.png"); plt.close()

fig, ax = plt.subplots(figsize=(9, 4))
t = tabla.sort_values("MdAPE", ascending=False)
ax.barh(t.index, t["MdAPE"], color=["#C44E52" if "final" in i else "#8C8C8C" for i in t.index])
for i, v in enumerate(t["MdAPE"]):
    ax.text(v, i, f" {v:.1f}%", va="center")
ax.set_xlabel("MdAPE en test (%)"); ax.set_title("Test (ene-abr 2021): modelo final vs. baselines")
plt.savefig(FIG / "test_comparacion_baselines.png"); plt.close()

print("\nTop 10 features:\n", imp.head(10).round(1).to_string())
