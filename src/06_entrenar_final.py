"""
06_entrenar_final.py
Entrena el modelo final (LightGBM) con todos los avisos de feb-2018 a dic-2020 (train + validación)
y lo guarda en models/modelo_final.joblib.

Entrada : data/processed/dataset_modelo.parquet   (generado por src/01 a src/03)
          reports/seleccion/config_final.json      (features e hiperparámetros elegidos en src/05)
Salida  : models/modelo_final.joblib

Uso:  py src/06_entrenar_final.py
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = "log_precio"
CATEGORICAS = ["barrio", "comuna"]

cfg = json.loads((ROOT / "reports/seleccion/config_final.json").read_text(encoding="utf-8"))
features = cfg["features"]
params = {**cfg["params"], "deterministic": True, "force_col_wise": True}

df = pd.read_parquet(ROOT / "data/processed/dataset_modelo.parquet")
train = df[df["split"].isin(["train", "val"])].copy()

# Imputación de superficie faltante: mediana de log_sup por ambientes (calculada en train)
med_sup = train.groupby("ambientes")["log_sup"].median()
med_sup_global = train["log_sup"].median()
train["log_sup"] = train["log_sup"].fillna(train["ambientes"].map(med_sup)).fillna(med_sup_global)

# Categóricas como texto con categorías fijas (se reutilizan al predecir)
categorias = {}
for c in CATEGORICAS:
    train[c] = train[c].astype(str).astype("category")
    categorias[c] = list(train[c].cat.categories)

modelo = lgb.LGBMRegressor(**params).fit(train[features], train[TARGET])

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"modelo": modelo, "features": features, "categorias": categorias,
             "med_sup": med_sup, "med_sup_global": med_sup_global, "target": TARGET,
             "entrenado_con": f"{train['mes'].min()} a {train['mes'].max()}", "n_train": len(train)},
            ROOT / "models/modelo_final.joblib")
print(f"Modelo final entrenado con {len(train):,} avisos ({train['mes'].min()} a {train['mes'].max()}), "
      f"{len(features)} features -> models/modelo_final.joblib")
