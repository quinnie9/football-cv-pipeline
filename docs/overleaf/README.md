# LaTeX del proyecto (Overleaf)

Tres documentos autocontenidos. Cada carpeta trae sus `.tex`, su `.bib` y sus imágenes, y no usa rutas de
fuera de ella. Para Overleaf: comprimir la carpeta en un .zip y usar *New Project → Upload Project*.
El compilador es **pdfLaTeX**, el que Overleaf usa por defecto.

Citas y referencias en **APA 7** (autor-año, por ejemplo «Redmon et al., 2016»). El informe sigue en
IEEEtran a dos columnas.

| Carpeta | Archivo principal | Qué es | Trae |
|---|---|---|---|
| `informe_ieee/` | `main.tex` | Informe en formato IEEE (documento de soporte de la exposición) | `referencias.bib` y `figuras/` (8 imágenes, lista abajo). Usa biblatex con `style=apa` y **Biber** |
| `guia_laboratorio/` | `guia_laboratorio.tex` | Guía de laboratorio: herramientas, dataset, pasos y comandos | Nada más. No cita en el texto: sus 4 referencias están escritas a mano en APA 7 al final. No usa `.bib` ni Biber |
| `estado_del_arte/` | `estado_del_arte_documento.tex` | El estado del arte como documento propio | `estado_del_arte.tex` (la sección) y `referencias.bib`. Usa biblatex con `style=apa` y **Biber** |

## Biber

El informe y el estado del arte usan `biblatex` con `style=apa` y `backend=biber`. Overleaf ejecuta
Biber solo. En una instalación local: `pdflatex main` → `biber main` → `pdflatex main` → `pdflatex main`
(o `latexmk -pdf main`). No sirven BibTeX ni `\bibliographystyle`. No cargar el paquete `cite`: choca con
biblatex.

Citas en el texto: `\parencite{clave}` da «(Autor, año)» y `\textcite{clave}` da «Autor (año)».

## Figuras del informe (`informe_ieee/figuras/`)

| Archivo | Figura | Dónde se discute |
|---|---|---|
| (TikZ, sin archivo) | Pipeline evaluado | Metodología, arquitectura |
| `curvas_entrenamiento.png` | Pérdidas y métricas por época; checkpoint de la época 45 | Metodología, detector |
| `curva_PR_val.png` | Curvas precisión–recall por clase en validación | Resultados, detección por clase |
| `particion_por_partido.png` | AP50 sin fuga: prueba limpia de 4 partidos apartados (grupo frente a reentrenado) y prueba ampliada (reentrenado frente a COCO) | Resultados, evaluación sin fuga |
| `matriz_confusion_norm_val.png` | Matriz de confusión normalizada (validación, confianza 0,2) | Resultados, matriz de confusión |
| `falsos_balon_pasada_dedicada.jpg` | Los 12 balones falsos de mayor confianza de la pasada a 1 280 px | Resultados, falsos positivos del balón |
| `fotograma_showcase_dfl.jpg` | Fotograma anotado del video de demostración | Resultados, equipos y cinemática |
| `camara_4s.jpg` y `camara_8s.jpg` | Velocidades con la cámara girando (4,4 s) y quieta (8 s) | Resultados, equipos y cinemática; Limitaciones |

## Notas

- `estado_del_arte.tex` es solo una sección, sin `\documentclass`. Se puede pegar en otro documento con
  `\input{estado_del_arte}`, pero ese documento debe cargar biblatex (usa `\parencite` y `\textcite`).
- `informe_ieee/referencias.bib` y `estado_del_arte/referencias.bib` tienen las mismas 45 entradas; cada
  documento imprime solo las que cita.
- Las figuras de resultados salen de `evaluation/figuras/` (scripts en `evaluation/scripts/`). La matriz de
  confusión se recorta en LaTeX (`trim`) solo para quitar márgenes blancos y el título en inglés.
- Reemplazan a `main.tex` y `lab.tex` (y sus .zip) de la versión anterior, que siguen en el historial de git.
