"""Paso 5. Curvas de entrenamiento guardadas en el checkpoint (sin ejecutar su
pickle) y tiempo de detección por cuadro en este computador (CPU)."""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import (DATASET, FIGURAS, PESOS_GRUPO, SALIDA,  # noqa: E402
                   leer_checkpoint_sin_ejecutar, preparar_ultralytics)

# ---------- Configuración y curvas ----------
ck = leer_checkpoint_sin_ejecutar(PESOS_GRUPO)
a, r = ck["train_args"], ck["train_results"]
ep = r["epoch"]
mejor = max(range(len(ep)), key=lambda i: r["metrics/mAP50-95(B)"][i])
config = {k: a[k] for k in ("model", "data", "epochs", "patience", "batch", "imgsz", "device", "seed",
                            "deterministic", "optimizer", "lr0", "close_mosaic", "mosaic", "fliplr")}
config.update({"fecha": ck["date"], "ultralytics": ck["version"], "commit": ck["git"]["commit"][:7],
               "mejor_epoca": ep[mejor], "tiempo_total_min": round(r["time"][-1] / 60, 1)})

AZUL, NARANJA, VERDE, ROSA = "#0072B2", "#E69F00", "#009E73", "#CC79A7"
TINTA, GRIS = "#222222", "#888888"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRIS, "axes.labelcolor": TINTA,
                     "xtick.color": GRIS, "ytick.color": GRIS})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for nombre, col in (("box", AZUL), ("cls", NARANJA), ("dfl", VERDE)):
    ax1.plot(ep, r[f"train/{nombre}_loss"], color=col, lw=2, label=f"{nombre} (entrenamiento)")
    ax1.plot(ep, r[f"val/{nombre}_loss"], color=col, lw=2, ls="--", label=f"{nombre} (validación)")
ax1.set_title("Pérdidas por época", color=TINTA, loc="left")
ax1.set_xlabel("época")
ax1.legend(frameon=False, fontsize=8, ncol=2)
for clave, etiqueta, col in (("metrics/mAP50(B)", "mAP50", AZUL), ("metrics/mAP50-95(B)", "mAP50-95", VERDE),
                             ("metrics/precision(B)", "precisión", NARANJA), ("metrics/recall(B)", "recall", ROSA)):
    ax2.plot(ep, r[clave], color=col, lw=2, label=etiqueta)
    ax2.annotate(etiqueta, (ep[-1], r[clave][-1]), xytext=(4, 0), textcoords="offset points",
                 va="center", fontsize=8, color=TINTA)
ax2.axvline(ep[mejor], color=GRIS, lw=1, ls=":")
ax2.annotate(f"checkpoint elegido\n(época {ep[mejor]})", (ep[mejor], 0.12), xytext=(-6, 0),
             textcoords="offset points", ha="right", fontsize=8, color=TINTA)
ax2.set_ylim(0, 1)
ax2.set_xlim(0, ep[-1] + 9)
ax2.set_title("Métricas en validación por época (4 clases)", color=TINTA, loc="left")
ax2.set_xlabel("época")
ax2.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(0.86, 0.18))
for ax in (ax1, ax2):
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.01, "YOLO11n ajustado, 50 épocas, 640 px, lote 16, Mac (MPS). Datos: historial guardado en "
         "best_yolov11n.pt. Validación = 38 imágenes de la partición de Roboflow v1.", fontsize=7.5, color=GRIS)
fig.tight_layout(rect=(0, 0.04, 1, 1))
FIGURAS.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURAS / "curvas_entrenamiento.png", dpi=160)

# ---------- Tiempo de detección por cuadro (CPU de este equipo) ----------
preparar_ultralytics()
from ultralytics import YOLO  # noqa: E402

modelo = YOLO(str(PESOS_GRUPO))
imgs = [cv2.imread(str(p)) for p in sorted((DATASET / "valid" / "images").glob("*.jpg"))]
tiempos = {}
for clave, kw in (("normal_640_conf020", dict(imgsz=640, conf=0.2)),
                  ("balon_1280_conf002", dict(imgsz=1280, conf=0.02, classes=[0]))):
    for im in imgs[:3]:
        modelo.predict(im, verbose=False, device="cpu", **kw)
    t0 = time.perf_counter()
    for im in imgs:
        modelo.predict(im, verbose=False, device="cpu", **kw)
    tiempos[clave] = round((time.perf_counter() - t0) / len(imgs) * 1000, 1)
total = tiempos["normal_640_conf020"] + tiempos["balon_1280_conf002"]
try:
    cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                         capture_output=True, text=True, timeout=30).stdout.strip()
except Exception:
    cpu = platform.processor()
tiempos.update({"cpu": cpu, "imagen": f"{imgs[0].shape[1]}x{imgs[0].shape[0]}",
                "ms_por_cuadro_ambas_pasadas": round(total, 1),
                "segundos_estimados_750_cuadros": round(total * 750 / 1000, 1),
                "nota": "Solo detección (sin ByteTrack, equipos, cámara ni dibujo). No es el Mac del grupo."})
out = {"configuracion_entrenamiento": config, "tiempos_cpu": tiempos}
json.dump(out, open(SALIDA / "resultados" / "05_curvas_y_tiempos.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
