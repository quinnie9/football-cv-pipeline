"""Rutas y utilidades compartidas por los scripts de la evaluación local.

Se importa añadiendo esta carpeta a sys.path desde cada script (los scripts se
ejecutan con `python -I`, que no la añade sola).
"""
from __future__ import annotations

import collections
import io
import os
import pickle
import zipfile
from pathlib import Path

# Rutas dentro del repositorio. Se pueden cambiar con variables de entorno.
REPO = Path(__file__).resolve().parents[2]              # raíz de football-cv-pipeline
SALIDA = REPO / "evaluation"                             # resultados/*.json y figuras/
FIGURAS = SALIDA / "figuras"
DATOS = Path(os.environ.get("EVAL_TRABAJO", SALIDA / "_trabajo"))  # corridas y yaml (no se versiona)
# Roboflow football-players-detection v1 (612/38/13), con train/, valid/ y test/ adentro
# (es lo que deja scripts/download_roboflow_dataset.py).
DATASET = Path(os.environ.get("EVAL_DATASET", REPO / "football-players-detection-1"))
PESOS_GRUPO = Path(os.environ.get("EVAL_PESOS", REPO / "models" / "best_yolov11n.pt"))  # release models-v1
PESOS_COCO = Path(os.environ.get("EVAL_PESOS_COCO", REPO / "models" / "yolo11n.pt"))    # YOLO11n de COCO
RAIZ_DATASET = DATASET  # README.roboflow.txt está en la raíz de la descarga
RUNS = DATOS / "runs"
DATA_YAML = DATOS / "data_v1_local.yaml"

CLASES = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}


def preparar_ultralytics() -> None:
    """Config de Ultralytics dentro del proyecto, sin estadísticas, todos los hilos."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(DATOS / "yolo_config"))
    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    from ultralytics import settings
    if settings.get("sync"):
        settings.update({"sync": False})


def escribir_data_yaml() -> Path:
    DATA_YAML.parent.mkdir(parents=True, exist_ok=True)
    DATA_YAML.write_text(
        f"path: {DATASET.as_posix()}\n"
        "train: train/images\nval: valid/images\ntest: test/images\n"
        "nc: 4\nnames:\n  0: ball\n  1: goalkeeper\n  2: player\n  3: referee\n",
        encoding="utf-8",
    )
    return DATA_YAML


def leer_checkpoint_sin_ejecutar(path: Path) -> dict:
    """Lee los metadatos de un .pt sin importar ni ejecutar ninguna clase del pickle."""

    class Stub:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, s):
            pass

    class SafeUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if module in ("builtins", "__builtin__") and name in ("set", "frozenset"):
                return {"set": set, "frozenset": frozenset}[name]
            return type(f"{module}.{name}", (Stub,), {})

        def persistent_load(self, pid):
            return None

    z = zipfile.ZipFile(path)
    nombre = next(n for n in z.namelist() if n.endswith("data.pkl"))
    obj = SafeUnpickler(io.BytesIO(z.read(nombre))).load()
    return {k: v for k, v in obj.items() if k not in ("model", "ema", "optimizer")}


def leer_etiquetas(split: str):
    """Devuelve {nombre_imagen: [(clase, xc, yc, w, h), ...]} en coordenadas normalizadas."""
    out = {}
    for img in sorted((DATASET / split / "images").glob("*.jpg")):
        lab = DATASET / split / "labels" / (img.stem + ".txt")
        filas = []
        if lab.exists():
            for linea in lab.read_text().splitlines():
                p = linea.split()
                if len(p) == 5:
                    filas.append((int(p[0]), *map(float, p[1:])))
        out[img.name] = filas
    return out
