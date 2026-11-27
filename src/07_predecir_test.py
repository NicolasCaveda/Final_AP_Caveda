"""
07_predecir_test.py
Aplica el modelo final a los avisos de test (ene-2021 a abr-2021) y guarda las predicciones.

Entrada : data/processed/dataset_modelo.parquet, models/modelo_final.joblib
Salida  : reports/test/predicciones_test.csv  (alquiler real observado y predicho, en pesos de abr-2021)
          reports/test/metricas_test.csv

Uso:  py src/07_predecir_test.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
art = joblib.load(ROOT / "models/modelo_final.joblib")

df = pd.read_parquet(ROOT / "data/processed/dataset_modelo.parquet")
test = df[df["split"] == "test"].copy()

# Mismo preprocesamiento que en el entrenamiento (con los parámetros guardados)
test["log_sup"] = test["log_sup"].fillna(test["ambientes"].map(art["med_sup"])).fillna(art["med_sup_global"])
for c, cats in art["categorias"].items():
    test[c] = test[c].astype(str).astype(pd.CategoricalDtype(cats))

test["pred_log_precio"] = art["modelo"].predict(test[art["features"]])
test["pred_precio_real"] = np.exp(test["pred_log_precio"])

out = ROOT / "reports/test"
out.mkdir(parents=True, exist_ok=True)
cols = ["fuente", "id_aviso", "fecha_pub", "mes", "barrio", "comuna", "ambientes", "sup_total", "moneda",
        "precio_original", "precio_real", "pred_precio_real"]
test[cols].to_csv(out / "predicciones_test.csv", index=False)

y, p = test["precio_real"], test["pred_precio_real"]
ape = (p - y).abs() / y
metricas = pd.Series({"avisos": len(test), "MdAPE (%)": ape.median() * 100, "MAPE (%)": ape.mean() * 100,
                      "MAE ($ abr-2021)": (p - y).abs().mean(), "MdAE ($ abr-2021)": (p - y).abs().median(),
                      "RMSE log": np.sqrt(((test["pred_log_precio"] - test["log_precio"]) ** 2).mean()),
                      "sesgo (%)": (test["pred_log_precio"] - test["log_precio"]).mean() * 100,
                      "% dentro de ±10%": (ape <= 0.10).mean() * 100,
                      "% dentro de ±20%": (ape <= 0.20).mean() * 100})
metricas.to_csv(out / "metricas_test.csv", header=["valor"])
print(f"Test: {len(test):,} avisos ({test['mes'].min()} a {test['mes'].max()})")
print(metricas.round(2).to_string())
