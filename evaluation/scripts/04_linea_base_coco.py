"""Paso 4. Línea base: YOLO11n de COCO sin ajustar frente al modelo ajustado del grupo.

COCO no tiene jugador, portero ni árbitro, así que la comparación se hace con dos
clases comunes: «persona» (jugador + portero + árbitro) y «balón» (sports ball en
COCO). Las métricas usan las mismas funciones de Ultralytics (ap_per_class) y el
mismo emparejamiento que su validador. Como control, el mismo código calcula las
cuatro clases del modelo ajustado y se compara con la validación oficial (paso 2).
Incluye intervalos de confianza del 95 % por remuestreo de imágenes (bootstrap)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import DATASET, PESOS_COCO, PESOS_GRUPO, SALIDA, leer_etiquetas, preparar_ultralytics  # noqa: E402

preparar_ultralytics()
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.metrics import ap_per_class, box_iou  # noqa: E402

IOUV = np.linspace(0.5, 0.95, 10)
B = 2000
rng = np.random.default_rng(42)


def emparejar(pred_cls, true_cls, iou):
    """Mismo emparejamiento voraz que BaseValidator.match_predictions (Ultralytics 8.4)."""
    correct = np.zeros((len(pred_cls), len(IOUV)), dtype=bool)
    if len(pred_cls) == 0 or len(true_cls) == 0:
        return correct
    iou = iou * (true_cls[:, None] == pred_cls[None, :])
    matched = np.zeros((iou.shape[0], len(IOUV)), dtype=bool)
    for j in np.flatnonzero((iou >= IOUV.min()).any(0)):
        disponible = np.where(matched, 0, iou[:, j, None])
        k = disponible.argmax(0)
        correct[j] = disponible[k, range(len(IOUV))] >= IOUV
        matched[k, range(len(IOUV))] |= correct[j]
    return correct


def predecir(modelo, img, mapa, nms_fusion):
    r = modelo.predict(img, conf=0.001, iou=0.7, imgsz=640, max_det=300, verbose=False, device="cpu")[0]
    xyxy = r.boxes.xyxy
    conf = r.boxes.conf
    cls = r.boxes.cls.int().tolist()
    keep = [i for i, c in enumerate(cls) if c in mapa]
    if not keep:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0)
    xyxy, conf = xyxy[keep], conf[keep]
    nuevo = torch.tensor([mapa[cls[i]] for i in keep], dtype=torch.float32)
    if nms_fusion:  # tras fusionar clases, quitar duplicados de la misma persona
        k = torchvision.ops.batched_nms(xyxy, conf, nuevo, 0.7)
        k = k[conf[k].argsort(descending=True)]
        xyxy, conf, nuevo = xyxy[k], conf[k], nuevo[k]
    orden = conf.argsort(descending=True)
    return xyxy[orden].numpy(), conf[orden].numpy(), nuevo[orden].numpy()


def evaluar(por_imagen, clases):
    """por_imagen: lista de (correct, conf, pred_cls, true_cls). Devuelve métricas y bootstrap de AP50."""
    def calc(idx):
        tp = np.concatenate([por_imagen[i][0] for i in idx]) if idx else np.zeros((0, 10), bool)
        cf = np.concatenate([por_imagen[i][1] for i in idx])
        pc = np.concatenate([por_imagen[i][2] for i in idx])
        tc = np.concatenate([por_imagen[i][3] for i in idx])
        _, _, p, r, _, ap, uc, *_ = ap_per_class(tp, cf, pc, tc)
        return {int(c): (float(p[j]), float(r[j]), float(ap[j, 0]), float(ap[j].mean())) for j, c in enumerate(uc)}
    n = len(por_imagen)
    base = calc(list(range(n)))
    boots = {c: [] for c in clases}
    for _ in range(B):
        m = calc(list(rng.integers(0, n, n)))
        for c in clases:
            if c in m:
                boots[c].append(m[c][2])
    ic = {c: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for c, v in boots.items() if v}
    return base, ic


coco = YOLO(str(PESOS_COCO))
grupo = YOLO(str(PESOS_GRUPO))
NOMBRES2 = {0: "persona", 1: "balón"}
NOMBRES4 = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
res = {"nota": f"AP50 con IC 95 por ciento por bootstrap de imágenes (B={B})"}
for split, carpeta in (("val", "valid"), ("test", "test")):
    et = leer_etiquetas(carpeta)
    filas2 = {"coco": [], "grupo": []}
    filas4 = []
    for nombre, lab in et.items():
        img = cv2.imread(str(DATASET / carpeta / "images" / nombre))
        H, W = img.shape[:2]
        gt = np.array([[(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H] for _, x, y, w, h in lab]).reshape(-1, 4)
        gc4 = np.array([c for c, *_ in lab], dtype=float)
        gc2 = np.where(gc4 == 0, 1.0, 0.0)  # ball -> balón(1); resto -> persona(0)
        for clave, modelo, mapa, fusion in (("coco", coco, {0: 0, 32: 1}, False),
                                            ("grupo", grupo, {0: 1, 1: 0, 2: 0, 3: 0}, True)):
            bx, cf, pc = predecir(modelo, img, mapa, fusion)
            iou = box_iou(torch.tensor(gt, dtype=torch.float32), torch.tensor(bx, dtype=torch.float32)).numpy() if len(bx) and len(gt) else np.zeros((len(gt), len(bx)))
            filas2[clave].append((emparejar(pc, gc2, iou), cf, pc, gc2))
        bx, cf, pc = predecir(grupo, img, {0: 0, 1: 1, 2: 2, 3: 3}, False)
        iou = box_iou(torch.tensor(gt, dtype=torch.float32), torch.tensor(bx, dtype=torch.float32)).numpy() if len(bx) and len(gt) else np.zeros((len(gt), len(bx)))
        filas4.append((emparejar(pc, gc4, iou), cf, pc, gc4))
    res[split] = {}
    for clave in ("coco", "grupo"):
        base, ic = evaluar(filas2[clave], [0, 1])
        res[split][clave] = {NOMBRES2[c]: {"P": v[0], "R": v[1], "AP50": v[2], "AP50_95": v[3], "IC95_AP50": ic.get(c)}
                             for c, v in base.items()}
    base, ic = evaluar(filas4, [0, 1, 2, 3])
    res[split]["grupo_4_clases_control"] = {NOMBRES4[c]: {"P": v[0], "R": v[1], "AP50": v[2], "AP50_95": v[3], "IC95_AP50": ic.get(c)}
                                            for c, v in base.items()}
    print(split, json.dumps(res[split], ensure_ascii=False))
(SALIDA / "resultados").mkdir(parents=True, exist_ok=True)
json.dump(res, open(SALIDA / "resultados" / "04_linea_base_coco.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
