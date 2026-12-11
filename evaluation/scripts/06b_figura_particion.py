"""06b · Figura de la evaluación sin fuga (lee resultados/06_particion_por_partido.json).

Panel A: AP50 por clase en la prueba limpia (imágenes de validación y prueba de los 4 partidos apartados):
modelo del grupo (vio esos partidos en entrenamiento) frente al reentrenado (no los vio).
Panel B: AP50 de persona y balón en la prueba ampliada (los mismos partidos, más un ejemplar de cada
cuadro de entrenamiento): COCO sin ajustar frente al reentrenado; ninguno de los dos vio esos partidos.
Barras con IC 95 % por bootstrap de imágenes."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import FIGURAS, SALIDA  # noqa: E402

d = json.loads((SALIDA / "resultados" / "06_particion_por_partido.json").read_text(encoding="utf-8"))["bootstrap"]
COLOR = {"coco": "#9AA39A", "grupo": "#E08A2E", "reentrenado": "#3B6E16"}
ETIQ = {"coco": "COCO sin ajustar", "grupo": "Grupo (partición por imagen)", "reentrenado": "Reentrenado (por partido)"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [4, 2.4]})


def panel(ax, bloque, clases, nombres, modelos, titulo):
    ancho = 0.8 / len(modelos)
    for i, m in enumerate(modelos):
        xs, ys, lo, hi = [], [], [], []
        for j, c in enumerate(clases):
            v = bloque[c][m]
            xs.append(j + (i - (len(modelos) - 1) / 2) * ancho)
            ys.append(v["AP50"])
            ic = v["IC95"] or [v["AP50"], v["AP50"]]
            lo.append(max(v["AP50"] - ic[0], 0))
            hi.append(max(ic[1] - v["AP50"], 0))
        ax.bar(xs, ys, ancho * 0.92, color=COLOR[m], label=ETIQ[m])
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#333333", elinewidth=1, capsize=3)
        for x, y in zip(xs, ys):
            txt = f"{y:.2f}".replace(".", ",")
            if y > 0.15:  # dentro de la barra, para no chocar con el intervalo
                ax.text(x, 0.04, txt, ha="center", va="bottom", fontsize=8.5, color="white", fontweight="bold", zorder=5,
                        bbox=dict(facecolor=COLOR[m], edgecolor="none", pad=1.5))
            else:
                ax.text(x, y + 0.04, txt, ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(clases)), nombres)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("AP50")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    ax.set_title(titulo, fontsize=10, loc="left")
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)


lim = d["prueba_limpia"]
amp = d["prueba_ampliada"]
panel(axes[0], lim["4_clases"], ["ball", "goalkeeper", "player", "referee"],
      ["Balón", "Portero", "Jugador", "Árbitro"], ["grupo", "reentrenado"],
      f"(a) Prueba limpia: {lim['imagenes']} imágenes de 4 partidos apartados")
panel(axes[1], amp["persona_balon"], ["persona", "balon"], ["Persona", "Balón"], ["coco", "reentrenado"],
      f"(b) Prueba ampliada: {amp['imagenes']} imágenes")
handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[m]) for m in ["coco", "grupo", "reentrenado"]]
fig.legend(handles, [ETIQ[m] for m in ["coco", "grupo", "reentrenado"]], loc="lower center", ncol=3,
           frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
FIGURAS.mkdir(parents=True, exist_ok=True)
salida = FIGURAS / "particion_por_partido.png"
fig.savefig(salida, dpi=200, bbox_inches="tight")
print("escrito", salida)
