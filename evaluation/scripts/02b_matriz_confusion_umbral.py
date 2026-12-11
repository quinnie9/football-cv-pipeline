"""Paso 2b. Matriz de confusión con el umbral de confianza del pipeline (0,2).

En Ultralytics 8.4.219 la matriz de confusión de `val` se arma con `conf` de la
corrida (0,001 por defecto), lo que la llena de falsos positivos de confianza
casi nula. Aquí se repite la validación con conf=0,2 solo para obtener la matriz;
las métricas mAP siguen siendo las del paso 2."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import FIGURAS, PESOS_GRUPO, RUNS, SALIDA, escribir_data_yaml, preparar_ultralytics  # noqa: E402

preparar_ultralytics()
from ultralytics import YOLO  # noqa: E402

data = escribir_data_yaml()
res = {}
for split in ("val", "test"):
    m = YOLO(str(PESOS_GRUPO)).val(data=str(data), split=split, imgsz=640, batch=16, conf=0.2, device="cpu",
                                   plots=True, project=str(RUNS), name=f"{split}_640_conf020", exist_ok=True,
                                   verbose=False)
    d = Path(m.save_dir)
    shutil.copy(d / "confusion_matrix.png", FIGURAS / f"matriz_confusion_{split}.png")
    shutil.copy(d / "confusion_matrix_normalized.png", FIGURAS / f"matriz_confusion_norm_{split}.png")
    mat = m.confusion_matrix.matrix  # filas = predicho, columnas = real (última = fondo)
    res[split] = {"orden": ["ball", "goalkeeper", "player", "referee", "fondo"], "matriz_pred_x_real": mat.astype(int).tolist()}
    print(split, mat.astype(int).tolist())
json.dump(res, open(SALIDA / "resultados" / "02b_matriz_confusion_conf020.json", "w", encoding="utf-8"), indent=1)
