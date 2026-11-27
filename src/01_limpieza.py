"""
01_limpieza.py
Limpia y unifica los avisos de alquiler de departamentos en CABA de dos fuentes:
  - Zenodo (Rosanovich, 2024): oct-2017 a mar-2020  -> data/raw/zenodo/
  - Properati (dos dumps de Kaggle): dic-2019 a abr-2021 -> data/raw/properati/
Salida: data/processed/avisos_alquiler_caba.parquet

Uso:  py src/01_limpieza.py
"""
from pathlib import Path
import re
import unicodedata
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# Corte entre fuentes: Zenodo hasta 2019-12-31, Properati desde 2020-01-01.
# (Ene-mar 2020 están en ambas; se usan sólo para validar consistencia.)
CORTE = pd.Timestamp("2020-01-01")

# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def norm(s: pd.Series) -> pd.Series:
    """minúsculas, sin acentos, espacios simples."""
    def f(x):
        if not isinstance(x, str):
            return x
        x = unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode()
        return re.sub(r"\s+", " ", x.lower()).strip()
    return s.map(f)


# Barrio "comercial" (como aparece en los avisos) -> barrio oficial (48 barrios)
BARRIO_OFICIAL = {
    "palermo soho": "palermo", "palermo hollywood": "palermo", "palermo chico": "palermo",
    "palermo viejo": "palermo", "las canitas": "palermo",
    "barrio norte": "recoleta",
    "centro": "san nicolas", "centro / microcentro": "san nicolas",
    "catalinas": "san nicolas", "tribunales": "san nicolas",
    "congreso": "balvanera", "once": "balvanera", "abasto": "balvanera",
    "parque centenario": "caballito",
    "villa mitre": "villa general mitre",
    "pompeya": "nueva pompeya", "boca": "la boca", "paternal": "la paternal",
}

COMUNA = {
    1: ["retiro", "san nicolas", "puerto madero", "san telmo", "monserrat", "constitucion"],
    2: ["recoleta"],
    3: ["balvanera", "san cristobal"],
    4: ["la boca", "barracas", "parque patricios", "nueva pompeya"],
    5: ["almagro", "boedo"],
    6: ["caballito"],
    7: ["flores", "parque chacabuco"],
    8: ["villa soldati", "villa riachuelo", "villa lugano"],
    9: ["liniers", "mataderos", "parque avellaneda"],
    10: ["villa real", "monte castro", "versalles", "floresta", "velez sarsfield", "villa luro"],
    11: ["villa general mitre", "villa devoto", "villa del parque", "villa santa rita"],
    12: ["coghlan", "saavedra", "villa urquiza", "villa pueyrredon"],
    13: ["nunez", "belgrano", "colegiales"],
    14: ["palermo"],
    15: ["chacarita", "villa crespo", "la paternal", "villa ortuzar", "agronomia", "parque chas"],
}
BARRIO_A_COMUNA = {b: c for c, bs in COMUNA.items() for b in bs}

# Amenities extraídas del texto (mismo criterio para ambas fuentes)
AMENITIES_RE = {
    "pileta": r"pileta|piscina",
    "gimnasio": r"gimnasio|\bgym\b",
    "sum": r"\bs\.?u\.?m\b|salon de usos",
    "parrilla": r"parrilla|quincho",
    "balcon": r"balcon",
    "terraza": r"terraza",
    "cochera": r"cochera|garage|garaje",
    "amoblado": r"amoblad|amueblad",
    "aire_acond": r"aire acondicionado|\bsplit|\ba/a\b",
    "lavadero": r"lavadero|laundry",
    "seguridad": r"seguridad|vigilancia|porteria|encargado",
    "a_estrenar": r"a estrenar",
    "apto_prof": r"apto profesional",
    "luminoso": r"luminos|mucha luz|lleno de luz",
}
TEMPORARIO_RE = r"temporari|por dia|x dia|semanal|por semana|turist|airbnb"


def features_texto(txt: pd.Series) -> pd.DataFrame:
    t = norm(txt.fillna(""))
    out = pd.DataFrame(index=txt.index)
    for k, rx in AMENITIES_RE.items():
        out[f"txt_{k}"] = t.str.contains(rx, regex=True).astype("int8")
    out["temporario"] = t.str.contains(TEMPORARIO_RE, regex=True)
    # expensas: "expensas $ 4.500" / "expensas: 4500"
    exp = t.str.extract(r"expensas?[^0-9$]{0,25}\$?\s*([0-9][0-9\.]{2,8})(?![0-9])", expand=False)
    out["expensas_txt"] = pd.to_numeric(exp.str.replace(".", "", regex=False), errors="coerce")
    # antigüedad: "antiguedad 20 anos" / "20 anos de antiguedad"
    a1 = t.str.extract(r"antiguedad[^0-9]{0,15}(\d{1,3})\s*anos", expand=False)
    a2 = t.str.extract(r"(\d{1,3})\s*anos de antiguedad", expand=False)
    out["antig_txt"] = pd.to_numeric(a1.fillna(a2), errors="coerce")
    out.loc[out["txt_a_estrenar"] == 1, "antig_txt"] = out["antig_txt"].fillna(0)
    # superficie: "50 m2", "45 mts", "60 metros cuadrados" -> se toma el mayor valor plausible
    sup = t.str.extractall(r"(\d{2,3}(?:[\.,]\d{1,2})?)\s*(?:m2|mts2?|mt2|metros cuadrados|metros|mts\.)")[0]
    sup = pd.to_numeric(sup.str.replace(",", ".", regex=False), errors="coerce")
    out["sup_txt"] = sup[(sup >= 15) & (sup <= 1000)].groupby(level=0).max()
    # ambientes: "2 ambientes" / "monoambiente"
    amb = pd.to_numeric(t.str.extract(r"(\d)\s*amb", expand=False), errors="coerce")
    out["amb_txt"] = amb.where(amb.between(1, 8))
    out.loc[t.str.contains("monoambiente") & out["amb_txt"].isna(), "amb_txt"] = 1
    out["largo_desc"] = t.str.len()
    return out


# ----------------------------------------------------------------------------
# Zenodo
# ----------------------------------------------------------------------------
def cargar_zenodo() -> pd.DataFrame:
    z = pd.read_csv(RAW / "zenodo" / "alq.csv", sep="|", encoding="latin-1", low_memory=False)
    n0 = len(z)
    z["fecha_pub"] = pd.to_datetime(z["fecha_pub_aviso"], format="%d%b%Y", errors="coerce")
    z = z[z["fecha_pub"].notna()]                         # descarta fila corrida
    # descripciones: se unen por id + mes (mes en formato Stata = meses desde 1960-01)
    z["mes_stata"] = (z["fecha_pub"].dt.year - 1960) * 12 + z["fecha_pub"].dt.month - 1
    d = pd.read_csv(RAW / "zenodo" / "alq_descripcion.csv", sep="|", encoding="latin-1",
                    usecols=["id", "descripcion", "mes"], low_memory=False)
    d = d.rename(columns={"mes": "mes_stata"}).drop_duplicates(["id", "mes_stata"])
    d["mes_stata"] = pd.to_numeric(d["mes_stata"], errors="coerce")
    z = z.merge(d, on=["id", "mes_stata"], how="left")

    moneda = np.where(z["alq_usd"].notna(), "USD", "ARS")
    precio_orig = np.where(moneda == "USD", z["alq_usd"], z["alq_arg"])
    df = pd.DataFrame({
        "fuente": "zenodo",
        "id_aviso": z["id"].astype(str),
        "fecha_pub": z["fecha_pub"],
        "barrio_aviso": norm(z["barrio"]),
        "lat": z["lat"], "lon": z["lng"],
        "ambientes": z["amb"],
        "dormitorios": np.nan, "banos": np.nan,
        "sup_total": z["sup_tot"], "sup_cubierta": z["sup_cub"],
        "antiguedad": z["antig"], "expensas": z["exp"],
        "moneda": moneda, "precio_original": precio_orig,
        "precio_ars": z["alq_peso"], "precio_usd": z["alq_dolar"],
        "titulo": "", "descripcion": z["descripcion"],
        # amenities "nativas" de Zenodo (sólo existen en esta fuente)
        "zen_ascensor": (z["ascen"] > 0).astype("float"), "zen_frente": pd.to_numeric(z["frente"], errors="coerce"),
        "zen_contrafrente": z["contrafrente"],
    })
    print(f"[zenodo] filas crudas {n0:,} -> con fecha válida {len(df):,}")
    return df


# ----------------------------------------------------------------------------
# Properati
# ----------------------------------------------------------------------------
def cargar_properati() -> pd.DataFrame:
    partes = []
    for f in sorted((RAW / "properati").glob("*.zip")):
        with zipfile.ZipFile(f) as zf, zf.open("ar_properties.csv") as h:
            for ch in pd.read_csv(h, chunksize=200_000, low_memory=False):
                ch = ch[(ch["l2"] == "Capital Federal") & (ch["operation_type"] == "Alquiler")
                        & (ch["property_type"] == "Departamento")]
                partes.append(ch.assign(dump=f.stem))
    p = pd.concat(partes, ignore_index=True)
    n0 = len(p)
    p = p.drop_duplicates("id")                           # mismo aviso en los dos dumps
    print(f"[properati] filas CABA/alquiler/depto {n0:,} -> ids únicos {len(p):,}")
    df = pd.DataFrame({
        "fuente": "properati",
        "id_aviso": p["id"],
        "fecha_pub": pd.to_datetime(p["start_date"]),
        "barrio_aviso": norm(p["l3"]),
        "lat": p["lat"], "lon": p["lon"],
        "ambientes": p["rooms"], "dormitorios": p["bedrooms"], "banos": p["bathrooms"],
        "sup_total": p["surface_total"], "sup_cubierta": p["surface_covered"],
        "antiguedad": np.nan, "expensas": np.nan,
        "moneda": p["currency"], "precio_original": p["price"],
        "precio_ars": np.where(p["currency"] == "ARS", p["price"], np.nan),
        "precio_usd": np.where(p["currency"] == "USD", p["price"], np.nan),
        "titulo": p["title"], "descripcion": p["description"],
        "zen_ascensor": np.nan, "zen_frente": np.nan, "zen_contrafrente": np.nan,
    })
    return df


# ----------------------------------------------------------------------------
# Limpieza común
# ----------------------------------------------------------------------------
def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    log = {}
    def paso(nombre, mask):
        log[nombre] = int((~mask).sum())
        return df[mask]

    tx = features_texto(df["titulo"].fillna("") + " " + df["descripcion"].fillna(""))
    df = pd.concat([df.reset_index(drop=True), tx.reset_index(drop=True)], axis=1)
    df["antiguedad"] = df["antiguedad"].fillna(df["antig_txt"])
    df["expensas"] = df["expensas"].fillna(df["expensas_txt"])
    # superficie y ambientes faltantes: se completan con lo extraído del texto (queda registrado)
    df["sup_de_texto"] = (df["sup_total"].isna() & df["sup_txt"].notna()).astype("int8")
    df["sup_total"] = df["sup_total"].fillna(df["sup_txt"])
    df["amb_de_texto"] = (df["ambientes"].isna() & df["amb_txt"].notna()).astype("int8")
    df["ambientes"] = df["ambientes"].fillna(df["amb_txt"])

    # barrio oficial y comuna
    df["barrio"] = df["barrio_aviso"].replace(BARRIO_OFICIAL)
    df["comuna"] = df["barrio"].map(BARRIO_A_COMUNA)

    # corte temporal entre fuentes
    df = paso("fuera_de_corte", ((df.fuente == "zenodo") & (df.fecha_pub < CORTE)) |
                                ((df.fuente == "properati") & (df.fecha_pub >= CORTE)))
    df = paso("temporario", ~df["temporario"])
    df = paso("sin_precio", df["precio_original"].fillna(0) > 0)
    df = paso("moneda_invalida", df["moneda"].isin(["ARS", "USD"]))
    df = paso("barrio_desconocido", df["comuna"].notna())

    # rangos plausibles
    df.loc[~df["lat"].between(-34.71, -34.52) | ~df["lon"].between(-58.54, -58.33), ["lat", "lon"]] = np.nan
    df.loc[~df["sup_total"].between(15, 1000), "sup_total"] = np.nan
    df.loc[~df["sup_cubierta"].between(15, 1000), "sup_cubierta"] = np.nan
    df.loc[df["sup_cubierta"] > df["sup_total"], "sup_cubierta"] = np.nan
    df.loc[~df["ambientes"].between(1, 8), "ambientes"] = np.nan
    df.loc[~df["antiguedad"].between(0, 150), "antiguedad"] = np.nan
    df.loc[~df["banos"].between(1, 6), "banos"] = np.nan
    df.loc[~df["dormitorios"].between(0, 7), "dormitorios"] = np.nan
    # expensas: positivas, < 300.000 y menores al alquiler en pesos (si se conoce)
    exp_mala = ~df["expensas"].between(1, 300_000) | (df["expensas"] > df["precio_ars"])
    df.loc[exp_mala, "expensas"] = np.nan

    # duplicados de contenido (re-publicaciones idénticas): se queda la más antigua
    df = df.sort_values("fecha_pub")
    clave = ["fuente", "barrio", "ambientes", "sup_total", "moneda", "precio_original"]
    dup = df.duplicated(clave + ["lat", "lon"]) & df["lat"].notna() & df["sup_total"].notna()
    df = paso("duplicado_contenido", ~dup)

    # outliers de precio: por moneda y mes, fuera del 0.5%-99.5% del precio por m2
    df["mes"] = df["fecha_pub"].dt.to_period("M")
    m2 = df["precio_original"] / df["sup_total"]
    lo = m2.groupby([df["moneda"], df["mes"]]).transform(lambda s: s.quantile(0.005))
    hi = m2.groupby([df["moneda"], df["mes"]]).transform(lambda s: s.quantile(0.995))
    ok_m2 = m2.isna() | m2.between(lo, hi)
    plo = df.groupby(["moneda", "mes"])["precio_original"].transform(lambda s: s.quantile(0.005))
    phi = df.groupby(["moneda", "mes"])["precio_original"].transform(lambda s: s.quantile(0.995))
    df = paso("outlier_precio", ok_m2 & df["precio_original"].between(plo, phi))

    print("\nFilas descartadas por paso:")
    for k, v in log.items():
        print(f"  {k:<22}{v:>9,}")
    (ROOT / "reports").mkdir(exist_ok=True)
    pd.Series(log, name="filas_descartadas").rename_axis("paso").to_csv(ROOT / "reports" / "limpieza_log.csv")
    return df


def main():
    z = cargar_zenodo()
    p = cargar_properati()
    df = limpiar(pd.concat([z, p], ignore_index=True))

    cols = ["fuente", "id_aviso", "fecha_pub", "mes", "barrio_aviso", "barrio", "comuna", "lat", "lon",
            "ambientes", "dormitorios", "banos", "sup_total", "sup_cubierta", "antiguedad", "expensas",
            "moneda", "precio_original", "precio_ars", "precio_usd",
            "sup_de_texto", "amb_de_texto",
            "zen_ascensor", "zen_frente", "zen_contrafrente", "largo_desc"] + \
           [c for c in df.columns if c.startswith("txt_")] + ["titulo", "descripcion"]
    df = df[cols].reset_index(drop=True)
    df["mes"] = df["mes"].astype(str)
    df.to_parquet(OUT / "avisos_alquiler_caba.parquet", index=False)

    print(f"\nDataset final: {len(df):,} avisos x {df.shape[1]} columnas")
    print(df.groupby("fuente")["fecha_pub"].agg(["min", "max", "count"]))
    print("\nMoneda:\n", df["moneda"].value_counts(normalize=True).round(3))
    print("\nFaltantes (%):\n", (df.isna().mean() * 100).round(1)[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
