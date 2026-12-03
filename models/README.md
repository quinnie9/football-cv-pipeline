# Models

Los `.pt` **no** van en git. Descargá el fine-tune desde el Release:

**https://github.com/quinnie9/football-cv-pipeline/releases/tag/models-v1**

| Archivo | Rol |
|---------|-----|
| `best_yolov11n.pt` | Detector fine-tuned (Roboflow football-players-detection) |

```bash
# desde la raíz del repo
mkdir -p models
curl -L -o models/best_yolov11n.pt \
  "https://github.com/quinnie9/football-cv-pipeline/releases/download/models-v1/best_yolov11n.pt"
```

El baseline Ultralytics `yolo11n.pt` no se publica aquí; Ultralytics lo descarga solo si reentrenás. Notas de train: `training/` y `docs/experiments/`.
