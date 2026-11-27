"""
00_descargar_datos.py
Descarga los datos crudos a data/raw/ (no se versionan en el repositorio por su tamaño).

  Zenodo (CC BY 4.0)    alq.csv, alq_descripcion.csv            -> data/raw/zenodo/
  Kaggle (Properati)    dos dumps de ar_properties.csv (zip)    -> data/raw/properati/
                        requiere token de la API de Kaggle en ~/.kaggle/kaggle.json
  Bluelytics            dólar oficial y blue diario             -> data/raw/macro/
  datos.gob.ar (INDEC)  IPC nacional mensual                    -> data/raw/macro/

Uso:
  py src/00_descargar_datos.py             descarga lo que falte
  py src/00_descargar_datos.py --verificar sólo verifica que estén los archivos (y el md5 de Zenodo)

Nota: las series macro se actualizan con el tiempo. Los resultados del proyecto se generaron con
datos descargados el 19-nov-2026; los valores históricos no deberían cambiar.
"""
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

ZENODO = {  # archivo: md5 publicado en Zenodo (record 13826379)
    "alq.csv": "bdb557133166b76f2290c88e71d319fb",
    "alq_descripcion.csv": "9c2f8d2a0dda5b7f6e18341abed17a7e",
}
KAGGLE = {  # dataset de Kaggle: nombre local
    "jluza92/argentina-properati-listings-dataset-20202021": "properati_jluza92_2020-04_2021-04.zip",
    "juanmartnrodrguez/argentina-dataset-propiedades": "properati_juanmartn_2019-12_2021-01.zip",
}
MACRO = {
    "bluelytics_evolution.json": "https://api.bluelytics.com.ar/v2/evolution.json",
    "ipc_indec.csv": "https://apis.datos.gob.ar/series/api/series/?ids=148.3_INIVELNAL_DICI_M_26&format=csv&limit=1000",
}


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bajar(url: str, destino: Path):
    destino.parent.mkdir(parents=True, exist_ok=True)
    print(f"  descargando {destino.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "analisis-predictivo-alquileres"})
    with urllib.request.urlopen(req) as r, open(destino, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def main(verificar: bool):
    ok = True
    print("Zenodo")
    for nombre, hash_ in ZENODO.items():
        p = RAW / "zenodo" / nombre
        if not p.exists() and not verificar:
            bajar(f"https://zenodo.org/records/13826379/files/{nombre}?download=1", p)
        estado = "falta" if not p.exists() else ("ok" if md5(p) == hash_ else "MD5 DISTINTO")
        ok &= estado == "ok"
        print(f"  {nombre:<40}{estado}")

    print("Kaggle (Properati)")
    for ds, nombre in KAGGLE.items():
        p = RAW / "properati" / nombre
        if not p.exists() and not verificar:
            p.parent.mkdir(parents=True, exist_ok=True)
            print(f"  descargando {ds} ...", flush=True)
            subprocess.run([sys.executable, "-m", "kaggle", "datasets", "download", "-d", ds,
                            "-p", str(p.parent)], check=True)
            (p.parent / f"{ds.split('/')[1]}.zip").rename(p)
        ok &= p.exists()
        print(f"  {nombre:<40}{'ok' if p.exists() else 'falta'}")

    print("Macro")
    for nombre, url in MACRO.items():
        p = RAW / "macro" / nombre
        if not p.exists() and not verificar:
            bajar(url, p)
        ok &= p.exists()
        print(f"  {nombre:<40}{'ok' if p.exists() else 'falta'}")

    print("\nTodo listo." if ok else "\nFaltan archivos o hay diferencias (ver arriba).")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main("--verificar" in sys.argv) else 1)
