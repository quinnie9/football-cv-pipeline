"""Paso 2. Reproduce la validación del detector del grupo (bitácora HU-2.3) con el
mismo checkpoint y la misma partición, y guarda matriz de confusión y curvas.
También evalúa a 1280 px, el tamaño de la pasada dedicada del balón."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import (CLASES, FIGURAS, PESOS_GRUPO, RUNS, SALIDA,  # noqa: E402
                   escribir_data_yaml, preparar_ultralytics)

preparar_ultralytics()
from ultralytics import YOLO  # noqa: E402

data = escribir_data_yaml()
BITACORA = {  # docs/experiments/detector_validation_hu23.md (P, R, mAP50, mAP50-95)
    "val": {"all": (0.869, 0.727, 0.758, 0.482), "ball": (0.820, 0.200, 0.251, 0.066),
            "goalkeeper": (0.885, 0.926, 0.968, 0.675), "player": (0.942, 0.968, 0.976, 0.695),
            "referee": (0.828, 0.813, 0.837, 0.491)},
    "test": {"all": (0.821, 0.780, 0.766, 0.496), "ball": (0.673, 0.273, 0.255, 0.072),
             "goalkeeper": (0.883, 1.000, 1.000, 0.726), "player": (0.951, 0.950, 0.972, 0.696),
             "referee": (0.779, 0.897, 0.837, 0.489)},
}

FIGURAS.mkdir(parents=True, exist_ok=True)
resultados = {}
for split in ("val", "test"):
    for imgsz in (640, 1280):
        nombre = f"{split}_{imgsz}"
        m = YOLO(str(PESOS_GRUPO)).val(
            data=str(data), split=split, imgsz=imgsz, batch=16, device="cpu",
            plots=True, project=str(RUNS), name=nombre, exist_ok=True, verbose=False,
        )
        b = m.box
        filas = {"all": (float(b.mp), float(b.mr), float(b.map50), float(b.map))}
        for j, c in enumerate(b.ap_class_index):
            filas[CLASES[int(c)]] = (float(b.p[j]), float(b.r[j]), float(b.ap50[j]), float(b.ap[j]))
        resultados[nombre] = {"metricas": filas, "velocidad_ms_por_imagen": m.speed}
        print(nombre, json.dumps({k: [round(x, 3) for x in v] for k, v in filas.items()}))
        if imgsz == 640:
            d = Path(m.save_dir)
            # La matriz de confusión de esta corrida usa conf=0,001: se rehace en 02b con conf=0,2
            for f, destino in (("BoxPR_curve.png", f"curva_PR_{split}.png"),):
                if (d / f).exists():
                    shutil.copy(d / f, FIGURAS / destino)

# Comparación con la bitácora
dif = {}
for split in ("val", "test"):
    nuestro = resultados[f"{split}_640"]["metricas"]
    dif[split] = {c: [round(nuestro[c][i] - BITACORA[split][c][i], 3) for i in range(4)] for c in BITACORA[split]}
resultados["diferencia_con_bitacora_640"] = dif
(SALIDA / "resultados").mkdir(parents=True, exist_ok=True)
json.dump(resultados, open(SALIDA / "resultados" / "02_validacion.json", "w", encoding="utf-8"), indent=1)
print("diferencias (P, R, mAP50, mAP50-95):", json.dumps(dif))
