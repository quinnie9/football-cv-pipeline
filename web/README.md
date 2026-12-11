# Página web del proyecto (versión corregida)

Sitio estático del proyecto final de Deep Learning del Grupo 9: pipeline de video de fútbol con YOLO11n
ajustado, ByteTrack, K-Means, flujo óptico, homografía y velocidad. Reemplaza en contenido a la página de
Quinnie (https://football-cv-pipeline.vercel.app/), que tiene errores que solo Quinnie puede corregir en su sitio.
Está publicada en https://ebetancourtu.github.io/futbol-grupo9/ (GitHub Pages, repositorio ebetancourtu/futbol-grupo9, con los videos).

- `index.html`: la página completa, con el CSS y un script mínimo (botones «Ver en 0:04», que salta a 4,4 s,
  y «Ver en 0:08»).
  La única dependencia externa es la fuente Oswald de Google Fonts; sin conexión se usa una fuente del sistema.
- `assets/`: doce imágenes y cinco videos: el de la demo, `demo_04E9_0-11s.mp4` (11,5 s, H.264, 10,5 MB),
  y los cuatro de 30 s de la sección «Videos» (`sistema_completo_30s`, `seguimiento_bytetrack_30s`,
  `equipos_kmeans_30s` y `posesion_excluida_30s`; 1280 × 720, H.264, unos 6 MB cada uno). Los videos
  **no van en git** (`*.mp4` está en `.gitignore`): hay que subirlos a un release y copiarlos a `assets/`
  antes de publicar. Salen del clip DFL `08fd33_4`: la demo es el tramo 0–11,5 s del video 04, y los de 30 s
  son los videos 04, `tracking_solo`, `equipos_kmeans` y 02, recodificados en H.264.

Para verla basta con abrir `index.html` en el navegador.

## Qué corrige frente a la página original

| Página original | Esta versión |
|---|---|
| Aloja y muestra clips del Mundial 2022 | Ningún cuadro del Mundial ni de SoccerNet. Solo clips de la DFL y del dataset de Roboflow |
| «Un clip de 30 s tarda unos 28 s» | Los 28,5 s leyeron detecciones ya guardadas: no incluyen la detección y no es tiempo real |
| «Descuenta el movimiento de cámara» | Resta solo el desplazamiento del cuadro actual, no el acumulado: a los 4,4 s, con la cámara girando, las velocidades van de 11 a 29 km/h y el jugador 1, que camina, marca 27; a los 8 s, con la cámara quieta, van de 4 a 14 km/h |
| «Cuatro esquinas del césped» | 4 puntos de un parche de la cancha, tomados del tutorial de A. Tarek |
| Portada con un recuadro de posesión que suma 103 % | Portada sin posesión (cuadro de la demo). La posesión se explica como excluida |
| No dice que la partición es por imagen | Lo dice y lo mide: reentrenado sin fuga, con cuatro partidos apartados (evaluación local, §9), las personas se mantienen (0,96 frente a 0,75 de COCO) y el balón sigue en 0,27, pero árbitros y porteros bajan de 0,92 a 0,64 y de 0,95 a 0,71 |
| No da crédito al tutorial de Abdullah Tarek | Sección de créditos: arquitectura, clip 08fd33_4, homografía, máscara de cámara y regla de 70 px |
| No menciona la licencia de Ultralytics | AGPL-3.0, junto con las del dataset (CC BY 4.0) y del video (DFL) |
| Detector en el navegador con umbral 0,25 (el sistema usa 0,2) y «12 MB / 9 MB» | Se quitó. Los recursos son solo el repositorio y el tutorial de partida |

También se quitaron cifras que no están en la evaluación verificada (58 frente a ≈1 071 IDs, 10 144 posiciones,
317/750 cuadros, 12 % de cuadros con balón, parche de 23,32 × 68 m). Se añadieron la línea base de COCO, los
objetos encontrados con umbral 0,2 y el 42 % de balones mal ubicados. Todas las cifras salen de
`evaluation/EVALUACION_LOCAL.md`.

## Cómo publicarla (lo haría Quinnie)

Es HTML estático: no necesita compilación.

1. En el repositorio que alimenta el proyecto de Vercel, reemplazar el contenido de la página por esta carpeta
   (`index.html` y `assets/`), y borrar los videos del Mundial (`video/wc_*.mp4`) y la imagen `img/frame_a.jpg`.
   O bien crear un proyecto nuevo en Vercel (u otro alojamiento estático, como GitHub Pages) con esta carpeta.
2. Revisar que el release demo-v2 no siga ofreciendo los dos videos del Mundial 2022.
