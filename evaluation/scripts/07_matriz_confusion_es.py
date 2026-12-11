# -*- coding: utf-8 -*-
"""Matriz de confusión en español (validación, confianza 0,2) a partir de 02b_matriz_confusion_conf020.json.
Uso: python -I matriz_es.py <json> <salida.png>"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

datos = json.load(open(sys.argv[1], encoding="utf-8"))["val"]
m = np.array(datos["matriz_pred_x_real"], dtype=float)  # filas: predicha; columnas: real
nombres = {"ball": "Balón", "goalkeeper": "Portero", "player": "Jugador", "referee": "Árbitro", "fondo": "Fondo"}
etq = [nombres[o] for o in datos["orden"]]
norm = m / m.sum(axis=0, keepdims=True)

diapositiva = len(sys.argv) > 3 and sys.argv[3] == "diapositiva"  # sin pie (va en HTML), letra grande y fondo transparente
fs = 17 if diapositiva else 13
fig, ax = plt.subplots(figsize=(5.4, 5.0) if diapositiva else (8.2, 6.4), dpi=200)
ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
for i in range(m.shape[0]):
    for j in range(m.shape[1]):
        if m[i, j] == 0:
            continue
        oscuro = norm[i, j] > 0.55
        ax.text(j, i, f"{norm[i, j] * 100:.0f} %\n({int(m[i, j])})", ha="center", va="center",
                fontsize=fs - 1, color="white" if oscuro else "#1f2937", fontweight="bold" if i == j else "normal")
ax.set_xticks(range(5), etq, fontsize=fs, rotation=30 if diapositiva else 0, ha="right" if diapositiva else "center",
              rotation_mode="anchor")
ax.set_yticks(range(5), etq, fontsize=fs)
ax.set_xlabel("Clase real", fontsize=fs)
ax.set_ylabel("Clase predicha", fontsize=fs, labelpad=10)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="minor", length=0)
if not diapositiva:
    fig.text(0.5, 0.005, "Validación (38 imágenes), confianza 0,2. Cada columna suma 100 %; entre paréntesis, el número "
             "de objetos. Columna «Fondo»: detecciones sin objeto real.", ha="center", fontsize=8.5, color="#4b5563")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
else:
    fig.tight_layout()
fig.savefig(sys.argv[2], bbox_inches="tight", transparent=diapositiva)
print("ok", m.sum(axis=0).astype(int).tolist())
