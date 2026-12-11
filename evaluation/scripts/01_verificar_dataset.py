"""Paso 1. Comprueba que la copia pública es el mismo dataset que usó el grupo
(conteo de cajas por clase frente a docs/experiments/dataset_audit_v1.md) y
mide cuánto se comparten los clips entre particiones."""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import CLASES, RAIZ_DATASET, SALIDA, leer_etiquetas  # noqa: E402

AUDITORIA_GRUPO = {  # dataset_audit_v1.md
    "train": {"ball": 519, "goalkeeper": 435, "player": 12228, "referee": 1401},
    "valid": {"ball": 35, "goalkeeper": 27, "player": 754, "referee": 89},
    "test": {"ball": 11, "goalkeeper": 11, "player": 259, "referee": 29},
}
PAT = re.compile(r"^([0-9a-f]{6})_(\d+)_(\d+)_png\.rf\.")

res = {"conteos": {}, "coincide_con_auditoria": True, "clips": {}}
cuadros = {}
for split in ("train", "valid", "test"):
    et = leer_etiquetas(split)
    c = Counter(CLASES[f[0]] for filas in et.values() for f in filas)
    res["conteos"][split] = {"imagenes": len(et), **{k: c.get(k, 0) for k in AUDITORIA_GRUPO[split]}}
    if dict(c) != AUDITORIA_GRUPO[split]:
        res["coincide_con_auditoria"] = False
    fr = set()
    for n in et:
        m = PAT.match(n)
        if m:
            fr.add((f"{m.group(1)}_{m.group(2)}", int(m.group(3))))
    cuadros[split] = fr

tr = cuadros["train"]
clips_tr = {k for k, _ in tr}
for split in ("valid", "test"):
    fr = cuadros[split]
    clips = {k for k, _ in fr}
    vecino = sum(1 for (k, i) in fr if (k, i - 1) in tr or (k, i + 1) in tr)
    res["clips"][split] = {
        "cuadros": len(fr),
        "clips": len(clips),
        "clips_tambien_en_train": len(clips & clips_tr),
        "cuadros_identicos_en_train": len(fr & tr),
        "con_cuadro_vecino_en_train": vecino,
    }
res["clips"]["train"] = {"imagenes": res["conteos"]["train"]["imagenes"], "cuadros_distintos": len(tr), "clips": len(clips_tr)}
todos = clips_tr | {k for s in ("valid", "test") for k, _ in cuadros[s]}
res["clip_demo_08fd33_4_en_dataset"] = "08fd33_4" in todos
res["clips_08fd33_en_dataset"] = sorted(c for c in todos if c.startswith("08fd33"))
leme = (RAIZ_DATASET / "README.roboflow.txt").read_text(encoding="utf-8-sig", errors="replace").splitlines()
res["version_dataset"] = next(x.strip() for x in leme if x.strip())

SALIDA.mkdir(parents=True, exist_ok=True)
(SALIDA / "resultados").mkdir(exist_ok=True)
json.dump(res, open(SALIDA / "resultados" / "01_dataset.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
