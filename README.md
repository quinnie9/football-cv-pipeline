# football-cv-pipeline

Pipeline **offline** de visión por computador para análisis de video de fútbol.

| Etapa | Enfoque |
|-------|---------|
| Detección | **YOLO11n** fine-tuned (Ultralytics) |
| Tracking | **ByteTrack** |
| Equipos | K-Means sobre color de camiseta |
| Cámara | Optical flow (compensación de paneo) |
| Geometría | Homografía fija → metros |
| Métricas | Velocidad (km/h) y distancia (m) por track ID |
| Salida | Video anotado |

La posesión por proximidad balón–jugador existe como módulo exploratorio, pero **queda fuera del demo principal** (recall del balón ~0.20 en validación).

**Demos:** [Release `demo-v2`](https://github.com/quinnie9/football-cv-pipeline/releases/tag/demo-v2) · índice local en [`demo/README.md`](demo/README.md)

Basado en el tutorial de **Abdullah Tarek** ([football_analysis](https://github.com/abdullahtarek/football_analysis)), ver [Créditos](#créditos).

## Resultados verificados

Evaluación reproducible en [`evaluation/`](evaluation/EVALUACION_LOCAL.md) (scripts, JSON y figuras):

- Las métricas oficiales se reproducen exactas: mAP50 0,758 en validación y 0,766 en prueba.
- **Partición:** la de Roboflow v1 es por imagen. Los clips de validación y prueba también tienen cuadros en
  entrenamiento. Para medirlo sin fuga se reentrenó apartando 4 de los 15 partidos (§9). En esos partidos:
  personas AP50 0,96 (COCO sin ajustar: 0,75), balón 0,27, árbitro 0,92 → 0,64 y portero 0,95 → 0,71.
  La fuga inflaba sobre todo árbitros y porteros.
- **Balón:** mide unos 11 × 12 px en 1920 × 1080 y unos 4 px a 640, menos que la celda de 8 px de P3. Con umbral
  0,2 se detectan 8 de 35 balones en validación, y el 42 % de los que se dibujan están mal ubicados.
- **Cámara:** la compensación resta solo el movimiento del cuadro actual, no el acumulado. En los giros, la
  velocidad se infla: a los 4,4 s del clip DFL, un jugador que camina marca 27 km/h.
- **Tiempo:** el pipeline completo en CPU (Ryzen 5 4600H) tarda unos 228 s para el clip de 30 s. No es tiempo
  real.

---

## Estructura

```text
trackers/                       # YOLO + ByteTrack
team_assigner/                  # color → 2 equipos
player_ball_assigner/           # posesión (opcional / off por defecto)
camera_movement_estimator/      # optical flow
view_transformer/               # homografía
speed_and_distance_estimator/   # km/h, m
utils/                          # bbox, video, labels
evaluation/                     # evaluación reproducible (scripts, JSON, figuras)
web/                            # página del proyecto (HTML estático)
scripts/                        # train helpers + run_* + showcase
configs/                        # data.yaml, H, mapas ID→jugador
data/lineups/                   # alineaciones WC2022 (JSON)
docs/                           # documento final y diapositivas (PDF), experimentos
demo/                           # README de videos (MP4 en Release)
training/                       # notas de entrenamiento
models/                         # pesos locales (gitignored)
input_videos/ · output_videos/  # clips locales (gitignored)
```

---

## Setup

Python **3.10+** (3.11 recomendado). `ffmpeg` útil para cortes.

```bash
cd football-cv-pipeline
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/smoke_test_imports.py
```

Pesos: descargá `best_yolov11n.pt` del Release [`models-v1`](https://github.com/quinnie9/football-cv-pipeline/releases/tag/models-v1) a `models/` (ver [`models/README.md`](models/README.md)). Dataset Roboflow: [`docs/DATASET.md`](docs/DATASET.md). Videos/licencias: [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md).

---

## Demo recomendada (showcase DFL)

Con stubs ya generados en local:

```bash
source .venv/bin/activate
python scripts/run_showcase.py \
  --video input_videos/sample.mp4 \
  --stub stubs/track_stubs.pkl \
  --camera-stub stubs/camera_movement_stub.pkl \
  --homography "" \
  --id-map "" \
  --output output_videos/showcase_sample.mp4 \
  --ball-mode off \
  --device mps
```

Corrida completa, con detección y sin pistas guardadas (rutas de stub nuevas), en CPU:

```bash
python scripts/run_showcase.py --video <clip DFL de 30 s> --model models/best_yolov11n.pt \
  --stub stubs/tracks_nuevo.pkl --camera-stub stubs/camara_nuevo.pkl \
  --homography "" --id-map "" --ball-mode off --device cpu --output output_videos/showcase_cpu.mp4
```

`main.py` redirige a este entrypoint. Más scripts por etapa: `scripts/run_tracking.py`, `run_teams.py`, `run_geometry_speed.py`, …

---

## Documentación

| Documento | Para qué |
|-----------|----------|
| [`docs/README.md`](docs/README.md) | Índice de toda la documentación |
| [`docs/Trabajo_final_G9.pdf`](docs/Trabajo_final_G9.pdf) | Documento final (estado del arte, metodología, resultados, guía de ejecución; APA 7) |
| [`docs/Presentacion_Grupo_9.pdf`](docs/Presentacion_Grupo_9.pdf) | Diapositivas de la exposición |
| [`evaluation/`](evaluation/EVALUACION_LOCAL.md) | Evaluación reproducible del detector, con la partición sin fuga |
| [`web/`](web/README.md) | Página del proyecto, versión corregida |
| [`docs/experiments/`](docs/experiments/) | Bitácoras por etapa (métricas, decisiones) |
| [`docs/INFORME_GRUPO.md`](docs/INFORME_GRUPO.md) | Informe interno de grupo |
| [`docs/PRESENTACION_TECNICA.md`](docs/PRESENTACION_TECNICA.md) | Guion de presentación |

---

## Qué no va en git

Videos, pesos (`.pt`), stubs (`.pkl`), dataset Roboflow, SoccerNet (NDA) y clones HF locales. Solo se versionan código, configs ligeros, lineups JSON y docs. Artefactos grandes en Releases: demos [`demo-v2`](https://github.com/quinnie9/football-cv-pipeline/releases/tag/demo-v2), pesos [`models-v1`](https://github.com/quinnie9/football-cv-pipeline/releases/tag/models-v1).

---

## Créditos

- **Tutorial de Abdullah Tarek**, [football_analysis](https://github.com/abdullahtarek/football_analysis): la
  arquitectura por módulos, el clip de ejemplo `08fd33_4`, la homografía por defecto y la máscara para estimar
  el movimiento de cámara.
- **Ultralytics YOLO11** ([ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)), con licencia AGPL-3.0.
- **Dataset:** Roboflow [football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) v1, con licencia CC BY 4.0.
- **Video de ejemplo:** DFL – Bundesliga Data Shootout (Kaggle).
- **Seguimiento:** ByteTrack (Zhang et al., ECCV 2022).

Los clips del Mundial 2022 y de SoccerNet solo se usaron localmente y no se redistribuyen (ver
[`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md)).

## Licencia

AGPL-3.0 (ver [`LICENSE`](LICENSE)), porque el proyecto usa y distribuye código basado en Ultralytics YOLO, que
tiene esa licencia.
