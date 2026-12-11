# Evaluación local del detector (11 de diciembre de 2026)

Evaluación hecha sin Quinnie, con el modelo publicado (`best_yolov11n.pt`, release models-v1) y una
copia pública del mismo dataset (Roboflow football-players-detection v1). Todo corre en CPU.

## Resumen

| Pregunta | Respuesta |
|---|---|
| ¿Las cifras del grupo se reproducen? | **Sí, exactas al tercer decimal** en validación y en prueba |
| ¿Con qué se entrenó? | Partición de Roboflow v1 (`configs/data.yaml`), 50 épocas, paciencia 20, lote 16, 640 px, AdamW, semilla 42, Mac (MPS), 17,9 min. El mejor checkpoint es el de la época 45 |
| ¿La partición separa por video? | **No.** Los 24 clips de validación y los 12 de prueba también tienen cuadros en entrenamiento. El clip de la demo (08fd33_4) no está en el dataset |
| ¿Cuánto mejora el ajuste fino frente a COCO? | Personas: AP50 de 0,67 a 0,97. Balón: de 0 (COCO no encuentra ninguno) a 0,23 |
| ¿Hay «demasiados falsos positivos» del balón? | **Sí, en el modo que usa el pipeline**: 4 de cada 10 balones que dibuja están en un sitio equivocado |
| ¿Cuánto infla las cifras la partición por imagen? | **Sobre todo en árbitros y porteros.** Reentrenado con partición por partido y medido en 4 partidos que no vio (§9): árbitro de 0,92 a 0,64, portero de 0,95 a 0,71; jugador casi igual (0,97 → 0,95). Personas, 0,96 frente a 0,75 de COCO; el balón sigue en 0,27 |
| ¿Cuánto tarda la detección? | En este CPU, 136 ms por cuadro con las dos pasadas: unos 100 s para un clip de 30 s. En el Mac del grupo, según su registro de validación, unos 12 ms por cuadro a 640 px (§8) |

## 1. Configuración real del entrenamiento

Leída del propio checkpoint, sin ejecutar su contenido. El archivo solo referencia clases de PyTorch y
Ultralytics.

| Parámetro | Valor |
|---|---|
| Modelo de partida | `yolo11n.pt` (COCO) |
| Datos | `configs/data.yaml` → train/valid/test de Roboflow v1 |
| Épocas / paciencia | 50 / 20 (se hicieron las 50) |
| Lote / tamaño de imagen | 16 / 640 px |
| Optimizador | AdamW, lr0 0,00125 |
| Aumentos | mosaico (se apaga en las últimas 10 épocas), volteo horizontal 0,5, HSV, escala 0,5 |
| Semilla | 42, modo determinista |
| Equipo y duración | Mac con GPU Apple (MPS), 17,9 minutos |
| Fecha y versión | 26-nov-2026, Ultralytics 8.4.219, commit `e9385bb` del repo |
| Checkpoint elegido | época 45 (mejor mAP50-95 en validación) |

![Curvas de entrenamiento](figuras/curvas_entrenamiento.png)

Las pérdidas de entrenamiento y validación bajan juntas y las métricas se estabilizan desde la época 30
aproximadamente. No hay señales de sobreajuste. El checkpoint se eligió con la validación, así que la
prueba es la única estimación que no participó en ninguna decisión, y solo tiene 13 imágenes.

## 2. El dataset y la partición

- La copia pública tiene exactamente las mismas cajas por clase que la auditoría del grupo
  (`dataset_audit_v1.md`) en las tres particiones: es el mismo dataset.
- Entrenamiento: 612 imágenes, que son 204 cuadros distintos de 54 clips, cada uno en 3 versiones aumentadas.
- Validación: 38 cuadros de 24 clips; **los 24 clips también aparecen en entrenamiento**, y 25 de los 38
  cuadros tienen en entrenamiento el cuadro vecino del mismo clip.
- Prueba: 13 cuadros de 12 clips; los 12 están en entrenamiento, y 9 tienen el cuadro vecino.
- Ningún cuadro se repite tal cual. El clip de la demo (`08fd33_4`) no está, pero sí otros cuatro clips del
  mismo grupo `08fd33` (0, 3, 6 y 9).
- Cajas en entrenamiento (paso 1, igual que la auditoría del grupo): 12 228 jugadores, 1 401 árbitros,
  519 balones y 435 porteros, unos 24 jugadores por cada balón.
- Tamaño del balón (las 565 cajas de las tres particiones; todas las imágenes son de 1920 × 1080): mediana de
  11 × 12 px, y el 82 % tiene el lado mayor entre 10 y 20 px. Al reducir la imagen a 640 px queda en unos
  4 px, menos que la celda de 8 px de la escala más fina de YOLO11 (P3). El balón del cuadro de ejemplo de la
  presentación (`40cd38_7_6`, prueba) mide 12,6 × 13,2 px.
- La velocidad se calcula en ventanas de 15 cuadros y se descartan los valores mayores de 36 km/h
  (`speed_and_distance_estimator.py`, parámetros `frame_window` y `max_speed_kmh`).

**Cómo decirlo:** «Usamos la partición oficial de Roboflow, que es por imagen y no por video. Las métricas
miden cuadros nuevos de clips ya vistos y probablemente son optimistas. La demo es sobre un clip que el
modelo no vio, y ahí la evaluación es visual».

## 3. Reproducción de las métricas (640 px)

P / R / mAP50 / mAP50-95. Coinciden con la bitácora HU-2.3 (diferencia 0,000 en todas las casillas).

| Clase | Validación (38 imágenes) | Prueba (13 imágenes) |
|---|---|---|
| Todas | 0,869 / 0,727 / 0,758 / 0,482 | 0,821 / 0,780 / 0,766 / 0,496 |
| Jugador | 0,942 / 0,968 / 0,976 / 0,695 | 0,951 / 0,950 / 0,972 / 0,696 |
| Portero | 0,885 / 0,926 / 0,968 / 0,675 | 0,883 / 1,000 / 1,000 / 0,726 |
| Árbitro | 0,828 / 0,813 / 0,837 / 0,491 | 0,779 / 0,897 / 0,837 / 0,489 |
| Balón | 0,820 / 0,200 / 0,251 / 0,066 | 0,673 / 0,273 / 0,255 / 0,072 |

**A 1280 px** (el tamaño de la pasada del balón), el recall del balón sube de 0,20 a 0,30 en validación y de
0,27 a 0,36 en prueba, y su mAP50 de 0,25 a 0,31. Pero baja la precisión de las demás clases, porque el
modelo se entrenó a 640 px.

## 4. Matriz de confusión (umbral 0,2, el del pipeline)

![Matriz de confusión en validación](figuras/matriz_confusion_val.png)

Versión en español, la de la presentación: `figuras/matriz_confusion_es_val.png`, dibujada con
`scripts/07_matriz_confusion_es.py` a partir de `resultados/02b_matriz_confusion_conf020.json` (mismos conteos).

Lectura de la validación:

- **Balón:** detecta 8 de 35 y se le escapan 26. Es el problema principal, y no es de confusión con otras
  clases: simplemente no lo ve.
- **Jugador:** 733 de 754. Solo 3 confundidos con árbitro y 1 con portero.
- **Árbitro:** 74 de 89. 5 confundidos con jugador y 10 sin detectar.
- **Portero:** 25 de 27.
- **Falsos positivos sobre el fondo:** 70 «jugadores», 28 «árbitros», 4 «porteros» y 5 «balones». No se
  revisaron uno por uno; pueden ser personas sin etiquetar fuera del campo.

En prueba el patrón se repite: balón 3 de 11, jugador 248 de 259, árbitro 26 de 29 y portero 11 de 11.

Ojo: en Ultralytics 8.4.219 la matriz de `val` usa por defecto todas las detecciones, incluso las de
confianza 0,001, y sale llena de falsos positivos. Por eso se repitió con conf = 0,2.

## 5. Línea base: COCO sin ajustar frente al modelo del grupo

COCO no tiene jugador, portero ni árbitro. La comparación usa dos clases comunes: **persona** (las tres
clases juntas) y **balón** (sports ball en COCO). Para los dos modelos se usa el mismo procedimiento, con
las funciones de métricas de Ultralytics. El intervalo de confianza del 95 % del AP50 se obtuvo remuestreando
imágenes 2000 veces (bootstrap).

| Conjunto | Clase | COCO sin ajustar: AP50 [IC 95 %] | Modelo del grupo: AP50 [IC 95 %] |
|---|---|---|---|
| Validación | Persona | 0,67 [0,63–0,72] | **0,97 [0,96–0,98]** |
| Validación | Balón | 0,00 (0 de 35) | **0,23 [0,11–0,38]** |
| Prueba | Persona | 0,67 [0,62–0,73] | **0,96 [0,94–0,98]** |
| Prueba | Balón | 0,00 (0 de 11) | **0,28 [0,00–0,55]** |

- El ajuste fino sube el AP50 de las personas en 30 puntos, con intervalos que no se tocan, y además
  distingue jugador, portero y árbitro, cosa que COCO no puede.
- **COCO sí tiene la clase «sports ball», pero no encontró ni un balón** en las 51 imágenes. La frase
  «COCO solo devuelve person» queda respaldada con cifras.
- Los intervalos del balón son muy anchos: con 35 y 11 balones, cualquier cifra del balón es poco precisa.
- Control: el mismo código con las 4 clases da valores hasta 0,05 distintos de los oficiales en las clases con
  pocos ejemplos (portero, balón), por cómo se redimensiona cada imagen. Las cifras oficiales son las de la
  sección 3; esta tabla sirve para comparar los dos modelos entre sí.

## 6. El balón tal como lo usa el pipeline

El pipeline busca el balón con una pasada dedicada (`trackers/tracker.py`): 1280 px, confianza mínima 0,02,
solo la clase balón, cajas de 6 a 60 px, y se queda con la de mayor confianza. Aquí se repitió esa lógica en
las 51 imágenes. Se cuenta un acierto cuando el centro queda a menos de 20 px del balón real.

| Resultado por imagen (validación + prueba) | Imágenes |
|---|---|
| Hay balón y lo marca bien | 18 de 46 (39 %) |
| Hay balón y marca otra cosa | 12 de 46 (26 %) |
| Hay balón y no marca nada | 16 de 46 (35 %) |
| No hay balón y marca algo | 1 de 5 |

- **De los 31 balones que dibujaría, 13 están en un sitio equivocado (42 %).** La afirmación de Quinnie
  sobre los falsos positivos tiene respaldo en este modo.
- Con la pasada normal (640 px, confianza 0,2) hay pocos falsos (3 de 17 cajas), pero solo encuentra
  14 de 46 balones (30 %).
- Es decir, el umbral bajo cambia falsos negativos por falsos positivos: ninguna de las dos pasadas da un
  balón fiable para medir posesión.

![Falsos balones de mayor confianza](figuras/falsos_balon_pasada_dedicada.jpg)

Los falsos de mayor confianza son, a simple vista, manchas blancas del césped que parecen puntos de penal o
del centro, y algunos botines y medias.

## 7. Tiempo de detección

En este equipo (AMD Ryzen 5 4600H, solo CPU, imágenes de 1920 × 1080):

| Pasada | ms por cuadro |
|---|---|
| Normal (640 px) | 41 |
| Balón (1280 px) | 95 |
| Las dos | 136 → unos **100 s para los 750 cuadros** de un clip de 30 s |

Es solo la detección, sin ByteTrack, equipos, cámara ni dibujo. El Mac del grupo es más rápido: la
estimación con sus registros está en la §8 (Quinnie no midió la detección en los videos de la demo). En
cualquier caso, los 28,5 s que reporta el repo no incluyen esta etapa.

**Pipeline completo en este equipo (11-dic).** Corrió de principio a fin sobre el clip DFL de 30 s
(`08fd33_4`, 750 cuadros), en CPU y sin pistas guardadas: detección y ByteTrack, equipos, cámara, homografía
por defecto, velocidad y dibujo, con el balón apagado (la opción por defecto). Tardó **228 s** en total, de
los que unos 22 s fueron la instalación automática de `lap`: Ultralytics la instala sola la primera vez que
se usa ByteTrack, y ya está en `requirements.txt` del repo. Dio 10 145 posiciones transformadas. Es decir,
unos 3,4 min para 30 s de video: no es tiempo real. Comando (desde la raíz del repo):

```powershell
python scripts/run_showcase.py --video <clip DFL de 30 s> --model <best_yolov11n.pt> --stub <ruta nueva>.pkl `
  --camera-stub <ruta nueva>.pkl --homography "" --id-map "" --ball-mode off --device cpu --output <salida>.mp4
```

## 8. Respuestas de Quinnie y archivos del entrenamiento (11-dic)

Quinnie mandó los archivos de la carpeta de entrenamiento (no se versionan).

**Comparación con lo que medimos aquí:**
- `results.csv` es idéntico, época por época, al historial guardado en el checkpoint.
- `args.yaml` coincide salvo en cuatro valores que Ultralytics resuelve al empezar. Por ejemplo,
  `optimizer: auto` y `lr0: 0.01` quedan como AdamW con lr0 0,00125 en el checkpoint. Es el mismo
  entrenamiento.
- Su registro de validación en el Mac da exactamente las cifras de la sección 3.
- Su validación a 1280 px con confianza 0,02 da balón P 0,678, R 0,302 y mAP50 0,31, igual que la
  sección 3. Su matriz de confusión a ese umbral cuenta **14 balones bien detectados, 38 falsos y 21 sin
  detectar**, lo que confirma la sección 6.

**Lo que respondió:**

| Tema | Respuesta |
|---|---|
| Partición | Usó la de Roboflow v1 tal cual, por imagen, y no la volvió a partir. Acepta que los clips de validación están en entrenamiento y que queda como limitación. «Otro video» quería decir que los videos de la demo (DFL, Mundial, SoccerNet) no están en el dataset |
| Falsos positivos del balón | Con el umbral normal el problema es el recall (0,20). El ruido aparece al bajar a 0,02 y subir a 1280 px para forzar más balones en el Mundial y SoccerNet; por eso quitó la posesión |
| Video 04_E9 | `run_showcase.py` sobre el clip continuo, con las pistas y el movimiento de cámara ya guardados (stubs), la homografía por defecto (la del tutorial), el balón apagado y MPS. Los números son IDs de ByteTrack. El video salió de una versión anterior del código: la actual dibuja T1/T2 |
| SoccerNet | Clip Dortmund–Frankfurt. Marcó los puntos de la homografía a ojo en un cuadro cerca del minuto 20: es un parche aproximado de 50 × 40 m. La revisión fue visual, sin tabla de resultados |
| Tiempo de detección | No lo midió en los videos de la demo |

**Cifras de SoccerNet que quedaron en su registro** (sin bitácora, solo como referencia):
- unas 8 756 posiciones de jugadores pasadas a metros con esa homografía aproximada;
- balón detectado en 656 de 1 125 cuadros, y en unos 993 después de estabilizarlo, es decir, rellenando
  huecos. Con el 42 % de falsos de la sección 6, esa cifra no indica que el balón esté bien ubicado;
- posesión asignada en unos 781 cuadros, pero el 100 % a un solo equipo aunque hubo pases al otro. Es
  otra prueba de que la posesión no funciona.

Quinnie también dijo que el ID se reiniciaba cada vez que un jugador salía del campo calibrado. Eso no
cuadra con el código: el ID lo asigna ByteTrack y no depende de la homografía. Lo que sí pasa es que fuera
del parche no hay metros ni velocidad. Mejor no decirlo así en la exposición.

**Tiempo en el Mac** (Apple M5 Pro), sacado de sus registros de validación:
- a 640 px con la GPU (MPS), unos 12 ms por imagen (0,2 + 9,9 + 2,3);
- a 1280 px en CPU, unos 38 ms.

Es una estimación, porque la validación procesa por lotes. Para los 750 cuadros, la detección de jugadores
sumaría unos 10 s a los 28,5 s del resto del pipeline, y la pasada del balón otros 30 s si se activa. El
video 04_E9 no corrió la detección: usó pistas ya guardadas.

## 9. Evaluación sin fuga: partición por partido (11-dic)

Para medir cuánto infla las cifras la partición por imagen, se reentrenó YOLO11n apartando partidos completos
(`scripts/06_particion_por_partido.py`; figura `figuras/particion_por_partido.png`, con `06b_figura_particion.py`).

**Partición.** El nombre de cada imagen dice su partido (los 6 primeros caracteres, p. ej. `54745b`): hay 15.
Con semilla 42 se barajaron los 12 que tienen imágenes de validación o prueba y se apartaron en ese orden
hasta quitar al menos el 25 % de entrenamiento: `54745b`, `4b770a`, `2e57b9` y `573e61` (25,5 %).

| Conjunto | Imágenes | Para qué |
|---|---|---|
| Entrenamiento | 456 (152 cuadros × 3 aumentos) | Los otros 11 partidos |
| Selección | 36 | Validación y prueba oficiales de los otros partidos: escoger la mejor época |
| **Prueba limpia** | **15** (299 jugadores, 12 porteros, 35 árbitros, 15 balones) | Validación y prueba oficiales de los 4 partidos apartados |
| Prueba ampliada | 67 (58 balones) | La limpia más un ejemplar de cada cuadro de entrenamiento de esos partidos |

La prueba no se usó ni para entrenar ni para escoger el modelo. COCO tampoco vio esos partidos.

**Entrenamiento.** Misma configuración que el modelo del grupo (50 épocas, paciencia 20, lote 16, 640 px,
optimizador auto, semilla 42, determinista), en CPU, unas 2 h. Se cortó en la época 30 por el límite de uso
de la sesión y se reanudó desde `last.pt`. Mejor época: 49.

**Resultados** (AP50 con IC 95 % por bootstrap de imágenes, B = 2000; diferencias pareadas con los mismos
remuestreos):

| Prueba limpia (15 imágenes) | Grupo (vio esos partidos) | Reentrenado (no los vio) | Diferencia |
|---|---|---|---|
| Balón | 0,26 [0,07–0,47] | 0,27 [0,07–0,47] | +0,01 [−0,20 a 0,20] |
| Portero | 0,95 [0,88–1,00] | 0,71 [0,45–0,92] | **−0,24 [−0,50 a −0,05]** |
| Jugador | 0,97 [0,95–0,99] | 0,95 [0,93–0,98] | −0,02 [−0,04 a 0,00] |
| Árbitro | 0,92 [0,87–0,97] | 0,64 [0,44–0,81] | **−0,28 [−0,46 a −0,13]** |
| Persona (COCO: 0,75 [0,71–0,81]) | 0,97 | 0,96 [0,95–0,98] | frente a COCO: **+0,21 [0,16 a 0,25]** |

| Prueba ampliada (67 imágenes) | COCO | Reentrenado | Diferencia |
|---|---|---|---|
| Persona | 0,70 [0,68–0,72] | 0,97 [0,97–0,98] | **+0,27 [0,25 a 0,30]** |
| Balón | 0,00 | 0,29 [0,18–0,41] | **+0,29 [0,18 a 0,41]** |
| Portero / Jugador / Árbitro | — | 0,79 / 0,97 / 0,69 | — |

mAP50 global (validador de Ultralytics): grupo en la prueba limpia 0,787; reentrenado 0,700 en la limpia y
0,713 en la ampliada. Las oficiales eran 0,758 (validación) y 0,766 (prueba).

**Lectura.**
- La fuga inflaba sobre todo **árbitros y porteros**: en partidos no vistos caen 0,24 a 0,28, y el intervalo
  de la diferencia no incluye el cero, así que no es ruido. Son las clases con menos ejemplos y su uniforme
  cambia de un partido a otro. La hipótesis, sin probar, es que el modelo había aprendido los uniformes
  de esos partidos.
- **Jugadores y personas casi no cambian** (−0,01 a −0,02). La ganancia del ajuste fino sobre COCO
  (+0,21 a +0,27) se mantiene en partidos que el modelo no vio.
- **El balón no cambia** (0,27 frente a 0,26): su problema no es la fuga sino el tamaño y el desbalance (§2).
- No se repitió con otras semillas. El reentrenado tuvo un 25 % menos de datos, así que parte de la caída de
  árbitros y porteros puede deberse a eso.

**Cómo decirlo:** «Lo medimos sin fuga: reentrenamos dejando fuera cuatro partidos completos. En esos partidos
el modelo encuentra a las personas igual de bien (0,96, frente a 0,75 de COCO), el balón sigue bajo (0,27) y
lo que estaba inflado eran árbitros y porteros: bajan de 0,92 a 0,64 y de 0,95 a 0,71».

## Limitaciones

- Validación y prueba son pequeñas (38 y 13 imágenes), y ambas comparten clips con entrenamiento.
- El criterio de acierto del balón (20 px) es propio de esta evaluación y no viene del grupo.
- Salvo la §9, las cifras de este documento usan el modelo del grupo, sin reentrenar.
- La §9 tiene una sola semilla y una prueba limpia de 15 imágenes: sus intervalos son anchos. El modelo
  reentrenado tuvo un 25 % menos de datos, así que parte de su caída puede deberse a eso y no solo a la fuga.

## Cómo repetirlo

Hace falta, sin versionar:
- el dataset Roboflow football-players-detection v1 en `football-players-detection-1/` (en la raíz del
  repo, con `train/`, `valid/` y `test/`; lo deja `scripts/download_roboflow_dataset.py`);
- los pesos del grupo en `models/best_yolov11n.pt` (release models-v1) y los de COCO en `models/yolo11n.pt`.

Las rutas se pueden cambiar con `EVAL_DATASET`, `EVAL_PESOS`, `EVAL_PESOS_COCO` y `EVAL_TRABAJO`
(carpeta de corridas, por defecto `evaluation/_trabajo/`). Desde `evaluation/scripts/`, con Ultralytics
8.4.219:

```bash
python -I 01_verificar_dataset.py; python -I 02_validar_modelo.py; python -I 02b_matriz_confusion_umbral.py
python -I 03_balon_como_en_el_pipeline.py; python -I 04_linea_base_coco.py; python -I 05_curvas_y_tiempos.py
# Sección 9 (unas 2 h en CPU): preparar, entrenar (o reanudar si se corta), evaluar y figura
python 06_particion_por_partido.py preparar; python 06_particion_por_partido.py entrenar
python 06_particion_por_partido.py evaluar; python 06b_figura_particion.py
# Matriz de confusión en español (con «diapositiva» al final sale la versión de la presentación, sin pie)
python -I 07_matriz_confusion_es.py ../resultados/02b_matriz_confusion_conf020.json ../figuras/matriz_confusion_es_val.png
```

Los resultados numéricos quedan en `resultados/*.json` y las figuras en `figuras/`.

Fuentes de los datos descargados:

- Dataset: copia pública en github.com/RockENZO/ML-object-detection-project, commit 4c61ef6, CC BY 4.0.
- Pesos del grupo: release models-v1, sha256 `da49846…78af9`, que coincide con el publicado.
- Pesos de COCO: release v8.3.0 de ultralytics/assets.
