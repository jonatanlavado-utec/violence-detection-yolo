# Detección de violencia en video con YOLO11s

Proyecto final del curso Visión Computacional (UTEC).

Dado un clip corto de video (16 frames, aproximadamente 1 segundo), el sistema dice si hay violencia y dibuja una caja donde ocurre el contacto. Usamos YOLO11s preentrenado en COCO, ajustado a una sola clase (`Violencia`), y una regla simple para decidir por video: se da la alerta si al menos `k` de los 16 frames tienen una caja con confianza mayor o igual a `conf`.

El informe está en [`informe/informe_final.tex`](informe/informe_final.tex).

## Resultados

F1 de la clase Violencia (métrica principal) y accuracy por video en 300 clips de test (150 violentos y 150 normales). Con ese tamaño de test, el margen de error es de unos ±4 puntos en F1 y ±3.5 en accuracy. Los umbrales se eligen maximizando el F1 en validation.

| Configuración | F1 | Accuracy |
|---|---|---|
| YOLO11s v2, `conf` 0.10 y `k` 6 (elegidos en validation) | 0.878 | 0.880 |
| YOLO11s v2, `conf` 0.2 y `k` 3 (los de la demo; se eligieron mirando test) | 0.887 | 0.890 |
| Lo mismo con filtro de personas | 0.851 | 0.863 |

El filtro de personas no mejora el resultado en este dataset. Lo usamos en la demo para evitar falsas alarmas con objetos (por ejemplo, un teclado). Todos los detalles están en el informe.

## Contenido

```
weights/best_v2.pt                       pesos finales de YOLO11s
notebooks/01_entrenamiento_colab.ipynb   entrenamiento y preparación de etiquetas (Colab)
notebooks/02_reproducir_resultados.ipynb evaluación con los pesos del repositorio, sin reentrenar
notebooks/03_alexnet_baseline.ipynb      baseline de comparación: AlexNet congelada con una capa lineal
splits/                                  nombres de los clips de train, validation y test
src/demo.py                              demo en vivo (cámara o video)
informe/                                 informe final
```

## Reproducir los resultados

Abrir `02_reproducir_resultados.ipynb` en Colab:

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jonatanlavado-utec/violence-detection-yolo/blob/main/notebooks/02_reproducir_resultados.ipynb)

El notebook descarga los videos de [Kaggle](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset), arma los mismos clips de validation y test, corre el modelo y muestra las tablas del informe. Conviene usar GPU. No se reentrena nada.

El notebook `03_alexnet_baseline.ipynb` funciona igual y reproduce el baseline de AlexNet del informe (accuracy 0.887).

El informe también reporta un LSTM sobre las características de YOLO y de AlexNet, y la fusión de ambos modelos. Ese código no está en este repositorio. Ninguno de esos métodos mejoró el resultado dentro del margen de error.

Los videos y los frames no están en el repositorio. Se descargan de Kaggle.

## Demo

```
pip install ultralytics opencv-python
python src/demo.py 0                 # cámara 0
python src/demo.py ruta/al/video.mp4
```

En la ventana hay dos deslizadores para `conf` y `k`. Teclas: `q` salir, `n` siguiente video, espacio pausa. Por defecto usa el filtro de personas; con `--no-gate` se desactiva.

## Datos

Real Life Violence Situations Dataset (Soliman et al., 2019), de Kaggle. Los videos se dividieron por video en 70 / 15 / 15 %; después de limpiar quedaron 643 clips de train, 270 de val y 300 de test. Las cajas de entrenamiento se etiquetaron a mano para este proyecto y no se incluyen en el repositorio.
