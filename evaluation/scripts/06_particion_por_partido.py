"""06 · Reentrenar YOLO11n con una partición por partido (sin fuga de datos) y compararlo.

La partición oficial de Roboflow v1 es por imagen: los partidos de validación y prueba también
tienen cuadros en entrenamiento. Aquí se apartan partidos completos para la prueba.

Diseño:
- Partidos de prueba: se barajan con semilla 42 los partidos que tienen imágenes de validación o
  prueba, y se toman en ese orden hasta apartar al menos el 25 % de las imágenes de entrenamiento.
- Entrenamiento: las imágenes de train (con sus 3 aumentos) de los demás partidos, con la misma
  configuración que el modelo del grupo (args.yaml del checkpoint): 50 épocas, paciencia 20,
  lote 16, 640 px, optimizer auto, semilla 42, determinista, close_mosaic 10. Aquí en CPU.
- Selección de la mejor época: con las imágenes de validación y prueba de los partidos que NO son
  de prueba. La prueba no se usa ni para entrenar ni para escoger el modelo.
- Prueba limpia: las imágenes originales de validación y prueba de los partidos apartados. Se
  evalúan las dos versiones: el modelo del grupo (que vio esos partidos) y el reentrenado (que no).
- Prueba ampliada (solo reentrenado y COCO no aplica): la prueba limpia más un ejemplar de cada
  cuadro de entrenamiento de los partidos apartados (los aumentos son solo volteo y brillo).

Uso (desde esta carpeta, con el entorno .venv_dl_cpu):
    python 06_particion_por_partido.py preparar
    python 06_particion_por_partido.py entrenar
    python 06_particion_por_partido.py reanudar   # si se interrumpió
    python 06_particion_por_partido.py evaluar
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from comun import DATASET, DATOS, PESOS_COCO, PESOS_GRUPO, SALIDA, preparar_ultralytics

BASE = DATOS / "particion_por_partido"
RUN_DIR = DATOS / "runs" / "particion_por_partido"
NOMBRE_RUN = "yolo11n_por_partido"
RESULTADO = SALIDA / "resultados" / "06_particion_por_partido.json"
PATRON = re.compile(r"^([0-9a-f]{6})_(\d+)_(\d+)_png")
NOMBRES = ["ball", "goalkeeper", "player", "referee"]


def partes(f: Path):
    m = PATRON.match(f.name)
    return m.group(1), m.group(2), m.group(3)  # partido, clip, cuadro


def preparar() -> dict:
    imgs = {s: sorted((DATASET / s / "images").glob("*.jpg")) for s in ["train", "valid", "test"]}
    tr_por_partido = Counter(partes(f)[0] for f in imgs["train"])
    ev = imgs["valid"] + imgs["test"]
    candidatos = sorted({partes(f)[0] for f in ev})
    rng = random.Random(42)
    rng.shuffle(candidatos)
    total_tr = len(imgs["train"])
    apartados, quitadas = [], 0
    for p in candidatos:
        if quitadas / total_tr >= 0.25:
            break
        apartados.append(p)
        quitadas += tr_por_partido[p]
    ap = set(apartados)

    train = [f for f in imgs["train"] if partes(f)[0] not in ap]
    val_sel = [f for f in ev if partes(f)[0] not in ap]
    prueba_limpia = [f for f in ev if partes(f)[0] in ap]
    vistos, extra = set(), []
    for f in imgs["train"]:
        clave = partes(f)
        if clave[0] in ap and clave not in vistos:
            vistos.add(clave)
            extra.append(f)
    prueba_ampliada = prueba_limpia + extra

    BASE.mkdir(parents=True, exist_ok=True)
    listas = {"train": train, "val_seleccion": val_sel, "prueba_limpia": prueba_limpia,
              "prueba_ampliada": prueba_ampliada}
    for nombre, lst in listas.items():
        (BASE / f"{nombre}.txt").write_text("\n".join(f.resolve().as_posix() for f in lst) + "\n",
                                            encoding="utf-8")
    for nombre_yaml, val in [("data_entrenar.yaml", "val_seleccion"),
                             ("data_prueba_limpia.yaml", "prueba_limpia"),
                             ("data_prueba_ampliada.yaml", "prueba_ampliada")]:
        (BASE / nombre_yaml).write_text(
            f"train: {(BASE / 'train.txt').as_posix()}\nval: {(BASE / (val + '.txt')).as_posix()}\n"
            f"nc: 4\nnames: {NOMBRES}\n", encoding="utf-8")

    def contar(lst):
        c = Counter()
        for f in lst:
            lab = f.parent.parent / "labels" / (f.stem + ".txt")
            for linea in lab.read_text().splitlines():
                if linea.split():
                    c[NOMBRES[int(linea.split()[0])]] += 1
        return dict(c)

    resumen = {
        "partidos_apartados": apartados,
        "orden_barajado_semilla_42": candidatos,
        "imagenes": {k: len(v) for k, v in listas.items()},
        "fraccion_train_quitada": round(quitadas / total_tr, 3),
        "cajas": {k: contar(v) for k, v in listas.items()},
    }
    print(json.dumps(resumen, ensure_ascii=False, indent=1))
    (BASE / "resumen_particion.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
    return resumen


def entrenar():
    preparar_ultralytics()
    from ultralytics import YOLO
    model = YOLO(str(PESOS_COCO))
    model.train(data=str(BASE / "data_entrenar.yaml"), epochs=50, patience=20, batch=16, imgsz=640,
                optimizer="auto", seed=42, deterministic=True, close_mosaic=10, device="cpu",
                workers=4, project=str(RUN_DIR), name=NOMBRE_RUN, exist_ok=True, plots=True,
                verbose=True)


def reanudar():
    """Continúa un entrenamiento interrumpido desde last.pt (mismos argumentos guardados)."""
    preparar_ultralytics()
    from ultralytics import YOLO
    YOLO(str(RUN_DIR / NOMBRE_RUN / "weights" / "last.pt")).train(resume=True)


def evaluar():
    preparar_ultralytics()
    from ultralytics import YOLO
    mejor = RUN_DIR / NOMBRE_RUN / "weights" / "best.pt"
    salida = {"particion": json.loads((BASE / "resumen_particion.json").read_text(encoding="utf-8"))}

    def medir(pesos: Path, yaml: str, etiqueta: str):
        m = YOLO(str(pesos))
        r = m.val(data=str(BASE / yaml), imgsz=640, batch=16, device="cpu", conf=0.001, iou=0.7,
                  plots=False, verbose=False, project=str(RUN_DIR), name=f"val_{etiqueta}",
                  exist_ok=True)
        por_clase = {}
        for i, c in enumerate(r.box.ap_class_index):
            p, rc, ap50, ap = r.box.class_result(i)
            por_clase[NOMBRES[int(c)]] = {"P": round(float(p), 3), "R": round(float(rc), 3),
                                          "mAP50": round(float(ap50), 3),
                                          "mAP50-95": round(float(ap), 3)}
        res = {"todas": {"P": round(float(r.box.mp), 3), "R": round(float(r.box.mr), 3),
                         "mAP50": round(float(r.box.map50), 3),
                         "mAP50-95": round(float(r.box.map), 3)},
               "por_clase": por_clase}
        print(etiqueta, json.dumps(res, ensure_ascii=False))
        return res

    salida["prueba_limpia"] = {
        "modelo_grupo_vio_esos_partidos": medir(PESOS_GRUPO, "data_prueba_limpia.yaml", "grupo_limpia"),
        "reentrenado_sin_esos_partidos": medir(mejor, "data_prueba_limpia.yaml", "nuevo_limpia"),
    }
    salida["prueba_ampliada"] = {
        "reentrenado_sin_esos_partidos": medir(mejor, "data_prueba_ampliada.yaml", "nuevo_ampliada"),
    }
    args = RUN_DIR / NOMBRE_RUN / "results.csv"
    if args.exists():
        import csv
        filas = [{k.strip(): v for k, v in f.items()} for f in csv.DictReader(args.open(encoding="utf-8"))]
        mejor_fila = max(filas, key=lambda f: 0.1 * float(f["metrics/mAP50(B)"]) + 0.9 * float(f["metrics/mAP50-95(B)"]))
        salida["entrenamiento"] = {"epocas_corridas": len(filas), "mejor_epoca": int(float(mejor_fila["epoch"])),
                                   "mAP50_val_seleccion_mejor": round(float(mejor_fila["metrics/mAP50(B)"]), 3)}
    salida["bootstrap"] = bootstrap(mejor)
    RESULTADO.parent.mkdir(parents=True, exist_ok=True)
    RESULTADO.write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
    print("escrito", RESULTADO)


def bootstrap(mejor: Path, B: int = 2000) -> dict:
    """AP50 por clase con IC 95 % por remuestreo de imágenes, y diferencias pareadas entre modelos.

    Mismo cálculo que 04_linea_base_coco.py (ap_per_class y el emparejamiento de Ultralytics).
    Cuatro clases: modelo del grupo frente al reentrenado. Dos clases (persona y balón): además
    YOLO11n de COCO sin ajustar, que tampoco vio esos partidos."""
    import cv2
    import numpy as np
    import torch
    import torchvision
    from ultralytics import YOLO
    from ultralytics.utils.metrics import ap_per_class, box_iou

    iouv = np.linspace(0.5, 0.95, 10)

    def emparejar(pred_cls, true_cls, iou):
        correct = np.zeros((len(pred_cls), len(iouv)), dtype=bool)
        if len(pred_cls) == 0 or len(true_cls) == 0:
            return correct
        iou = iou * (true_cls[:, None] == pred_cls[None, :])
        matched = np.zeros((iou.shape[0], len(iouv)), dtype=bool)
        for j in np.flatnonzero((iou >= iouv.min()).any(0)):
            disponible = np.where(matched, 0, iou[:, j, None])
            k = disponible.argmax(0)
            correct[j] = disponible[k, range(len(iouv))] >= iouv
            matched[k, range(len(iouv))] |= correct[j]
        return correct

    def predecir(modelo, img, mapa, fusion):
        r = modelo.predict(img, conf=0.001, iou=0.7, imgsz=640, max_det=300, verbose=False, device="cpu")[0]
        cls = r.boxes.cls.int().tolist()
        keep = [i for i, c in enumerate(cls) if c in mapa]
        if not keep:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0)
        xyxy, conf = r.boxes.xyxy[keep], r.boxes.conf[keep]
        nuevo = torch.tensor([mapa[cls[i]] for i in keep], dtype=torch.float32)
        if fusion:
            k = torchvision.ops.batched_nms(xyxy, conf, nuevo, 0.7)
            xyxy, conf, nuevo = xyxy[k], conf[k], nuevo[k]
        orden = conf.argsort(descending=True)
        return xyxy[orden].numpy(), conf[orden].numpy(), nuevo[orden].numpy()

    def ap50(filas, idx):
        tp = np.concatenate([filas[i][0] for i in idx])
        cf = np.concatenate([filas[i][1] for i in idx])
        pc = np.concatenate([filas[i][2] for i in idx])
        tc = np.concatenate([filas[i][3] for i in idx])
        _, _, _, _, _, ap, uc, *_ = ap_per_class(tp, cf, pc, tc)
        return {int(c): float(ap[j, 0]) for j, c in enumerate(uc)}

    modelos = {"grupo": YOLO(str(PESOS_GRUPO)), "reentrenado": YOLO(str(mejor)), "coco": YOLO(str(PESOS_COCO))}
    n4 = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
    n2 = {0: "persona", 1: "balon"}
    salida = {"nota": f"AP50 con IC 95 % por bootstrap de imágenes (B={B}); diferencias pareadas con los mismos remuestreos"}
    for conjunto in ["prueba_limpia", "prueba_ampliada"]:
        rutas = [Path(p) for p in (BASE / f"{conjunto}.txt").read_text(encoding="utf-8").split()]
        f4 = {"grupo": [], "reentrenado": []}
        f2 = {"grupo": [], "reentrenado": [], "coco": []}
        for ruta in rutas:
            img = cv2.imread(str(ruta))
            H, W = img.shape[:2]
            lab = [list(map(float, l.split())) for l in (ruta.parent.parent / "labels" / (ruta.stem + ".txt")).read_text().splitlines() if l.split()]
            gt = np.array([[(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H] for _, x, y, w, h in lab]).reshape(-1, 4)
            gc4 = np.array([c for c, *_ in lab], dtype=float)
            gc2 = np.where(gc4 == 0, 1.0, 0.0)
            gtt = torch.tensor(gt, dtype=torch.float32)
            for clave in ["grupo", "reentrenado", "coco"]:
                usos = [("2", {0: 0, 32: 1} if clave == "coco" else {0: 1, 1: 0, 2: 0, 3: 0}, clave != "coco", gc2)]
                if clave != "coco":
                    usos.append(("4", {0: 0, 1: 1, 2: 2, 3: 3}, False, gc4))
                for tipo, mapa, fusion, gc in usos:
                    bx, cf, pc = predecir(modelos[clave], img, mapa, fusion)
                    iou = box_iou(gtt, torch.tensor(bx, dtype=torch.float32)).numpy() if len(bx) and len(gt) else np.zeros((len(gt), len(bx)))
                    (f2 if tipo == "2" else f4)[clave].append((emparejar(pc, gc, iou), cf, pc, gc))
        rng = np.random.default_rng(42)
        n = len(rutas)
        remuestreos = [list(rng.integers(0, n, n)) for _ in range(B)]
        res = {"imagenes": n}
        for tipo, filas, nombres in [("4_clases", f4, n4), ("persona_balon", f2, n2)]:
            base = {m: ap50(filas[m], list(range(n))) for m in filas}
            boots = {m: [ap50(filas[m], idx) for idx in remuestreos] for m in filas}
            bloque = {}
            for c, nombre in nombres.items():
                fila = {}
                for m in filas:
                    v = [b[c] for b in boots[m] if c in b]
                    fila[m] = {"AP50": round(base[m].get(c, float("nan")), 3),
                               "IC95": [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] if v else None}
                for a, b in [("reentrenado", "grupo"), ("reentrenado", "coco")]:
                    if a in filas and b in filas:
                        d = [x[c] - y[c] for x, y in zip(boots[a], boots[b]) if c in x and c in y]
                        if d:
                            fila[f"dif_{a}_menos_{b}"] = {"valor": round(base[a].get(c, 0) - base[b].get(c, 0), 3),
                                                          "IC95": [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]}
                bloque[nombre] = fila
            res[tipo] = bloque
        salida[conjunto] = res
        print(conjunto, json.dumps(res, ensure_ascii=False))
    return salida


if __name__ == "__main__":
    {"preparar": preparar, "entrenar": entrenar, "reanudar": reanudar, "evaluar": evaluar}[sys.argv[1]]()
