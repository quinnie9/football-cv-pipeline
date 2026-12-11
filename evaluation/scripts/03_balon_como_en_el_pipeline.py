"""Paso 3. Falsos positivos del balón con la misma lógica que usa el pipeline
(trackers/tracker.py): pasada normal (640 px, conf 0,2) y pasada dedicada
(1280 px, conf 0,02, solo clase ball, lado 6-60 px, se queda la caja de mayor
confianza). Se cuentan aciertos y errores imagen por imagen en validación y prueba."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import DATASET, FIGURAS, PESOS_GRUPO, SALIDA, leer_etiquetas, preparar_ultralytics  # noqa: E402

preparar_ultralytics()
from ultralytics import YOLO  # noqa: E402

DIST_MAX = 20.0  # px: el centro predicho cae a menos de 20 px del balón real


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def centro(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def acierta(pred, gts):
    """Devuelve (acierta_por_centro, acierta_por_iou50) contra cualquier balón real."""
    pc = centro(pred)
    por_centro = any(np.hypot(pc[0] - centro(g)[0], pc[1] - centro(g)[1]) <= DIST_MAX for g in gts)
    por_iou = any(iou(pred, g) >= 0.5 for g in gts)
    return por_centro, por_iou


modelo = YOLO(str(PESOS_GRUPO))
res = {}
falsos = []  # para la figura de ejemplos
for split in ("valid", "test"):
    et = leer_etiquetas(split)
    tot = {"imagenes": 0, "con_balon": 0,
           "normal": {"cajas": 0, "aciertos_centro": 0, "falsos_centro": 0, "balones_encontrados": 0},
           "dedicada_todas": {"cajas": 0, "aciertos_centro": 0, "falsos_centro": 0, "balones_encontrados": 0},
           "dedicada_top1": {"acierta": 0, "acierta_iou50": 0, "caja_equivocada": 0, "sin_caja_con_balon": 0,
                             "caja_sin_balon": 0, "nada_sin_balon": 0}}
    for nombre, filas in et.items():
        img = cv2.imread(str(DATASET / split / "images" / nombre))
        H, W = img.shape[:2]
        gts = [((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H)
               for c, xc, yc, w, h in filas if c == 0]
        tot["imagenes"] += 1
        tot["con_balon"] += bool(gts)

        # Pasada normal: la de model.track (conf 0,2, 640 px), solo cajas de balón
        r = modelo.predict(img, conf=0.2, imgsz=640, verbose=False, device="cpu")[0]
        cajas = [b.tolist() for b, c in zip(r.boxes.xyxy.numpy(), r.boxes.cls.numpy()) if int(c) == 0]
        # Pasada dedicada
        r2 = modelo.predict(img, conf=0.02, imgsz=1280, classes=[0], verbose=False, device="cpu")[0]
        cajas2 = [(b.tolist(), float(s)) for b, s in zip(r2.boxes.xyxy.numpy(), r2.boxes.conf.numpy())]
        plaus = [(b, s) for b, s in cajas2 if 6 <= b[2] - b[0] <= 60 and 6 <= b[3] - b[1] <= 60]

        for clave, lista in (("normal", cajas), ("dedicada_todas", [b for b, _ in plaus])):
            t = tot[clave]
            t["cajas"] += len(lista)
            ok = [acierta(b, gts)[0] for b in lista]
            t["aciertos_centro"] += sum(ok)
            t["falsos_centro"] += len(ok) - sum(ok)
            t["balones_encontrados"] += sum(1 for g in gts if any(acierta(b, [g])[0] for b in lista))
            if clave == "dedicada_todas":
                for (b, s), o in zip(plaus, ok):
                    if not o:
                        falsos.append((s, split, nombre, b))

        t = tot["dedicada_top1"]
        if plaus:
            b, s = max(plaus, key=lambda x: x[1])
            c_ok, i_ok = acierta(b, gts)
            if gts:
                t["acierta" if c_ok else "caja_equivocada"] += 1
                t["acierta_iou50"] += i_ok
            else:
                t["caja_sin_balon"] += 1
        else:
            t["sin_caja_con_balon" if gts else "nada_sin_balon"] += 1
    res[split] = tot
    print(split, json.dumps(tot, ensure_ascii=False))

# Figura: los falsos positivos de mayor confianza de la pasada dedicada
falsos.sort(key=lambda x: -x[0])
muestras = []
for s, split, nombre, b in falsos[:12]:
    img = cv2.imread(str(DATASET / split / "images" / nombre))
    cx, cy = map(int, centro(b))
    r = 60
    crop = img[max(0, cy - r):cy + r, max(0, cx - r):cx + r].copy()
    crop = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_NEAREST)
    cv2.putText(crop, f"conf {s:.2f}", (8, 228), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.circle(crop, (120, 120), 40, (0, 0, 255), 2)
    muestras.append(crop)
if muestras:
    while len(muestras) % 6:
        muestras.append(np.zeros_like(muestras[0]))
    filas = [np.hstack(muestras[i:i + 6]) for i in range(0, len(muestras), 6)]
    FIGURAS.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FIGURAS / "falsos_balon_pasada_dedicada.jpg"), np.vstack(filas), [cv2.IMWRITE_JPEG_QUALITY, 88])
res["criterio"] = f"acierto si el centro predicho queda a <= {DIST_MAX:.0f} px del centro de un balón real"
res["falsos_dedicada_total"] = len(falsos)
(SALIDA / "resultados").mkdir(parents=True, exist_ok=True)
json.dump(res, open(SALIDA / "resultados" / "03_balon.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
