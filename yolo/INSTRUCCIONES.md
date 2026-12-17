# Entrenar el detector (etapa 4) en el PC de la RTX 2060 Super

Tiempo total estimado: unos 30–60 min de entrenamiento más unos 5 min de predicción. Casi todo ese tiempo puedes dejarlo corriendo solo.

## 0. Qué copiar al PC de la GPU (con un USB o por la nube)

Copia la carpeta `projecte_escacs_solucion` **sin** `data/raw`, que son 1,8 GB y no hacen falta. Lo que sí hace falta es:

```
projecte_escacs_solucion/
├── utils.py
├── data/splits/      (manifest.csv, annotations.csv, classes.json)
├── data/yolo/        (fotos a 1280 px + etiquetas: ya generado con yolo/exportar_yolo.py; ~800 MB)
└── yolo/             (estos scripts)
```

## 1. Preparar Python (solo la primera vez)

En una terminal, dentro de `projecte_escacs_solucion`:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

La última línea tiene que imprimir `True NVIDIA GeForce RTX 2060 SUPER`. Si sale `False`, torch se ha instalado sin CUDA: repite el primer `pip install`.

## 2. Prueba rápida (1 época, unos 2 minutos)

```bash
python yolo/entrenar_yolo.py --rapido
```

Sirve para ver que encuentra las imágenes y que cabe en la memoria de la GPU. Si sale `CUDA out of memory`, en `yolo/entrenar_yolo.py` cambia `batch=8` por `batch=4`.

## 3. Entrenamiento de verdad

```bash
python yolo/entrenar_yolo.py
```

Son hasta 60 épocas; para antes si en 15 épocas no mejora. Al acabar quedan:
- `outputs/yolo/pieza_n_1024/weights/best.pt`: los pesos de la época con mejor mAP de validación.
- `outputs/yolo/pieza_n_1024/results.png`: las curvas de pérdida y de mAP (van al informe).

## 4. Guardar las detecciones de val y test

```bash
python yolo/predecir_yolo.py
```

Genera `outputs/detecciones_yolo.pkl`, de pocos MB.

## 5. Qué traer de vuelta a este ordenador

- `outputs/detecciones_yolo.pkl`
- toda la carpeta `outputs/yolo/pieza_n_1024/` (pesos, curvas, args.yaml)

Ponlo en las mismas rutas dentro de `projecte_escacs_solucion` y ejecuta `notebooks/04_detector.ipynb`. Ese notebook no necesita GPU ni ultralytics: elige los umbrales en validación con nuestras métricas y evalúa test una vez.

## Para el informe

- Modelo: YOLOv8n de Ultralytics, con pesos preentrenados en COCO (`yolov8n.pt`, https://github.com/ultralytics/ultralytics). No están entrenados con nuestro dataset.
- Una sola clase, `pieza`. Imágenes a 1024 px, 60 épocas como máximo, `patience` 15, semilla 42 y volteo horizontal.
- Se usa la partición del notebook 01, no la de Roboflow.
- Los mAP que imprime Ultralytics **no** son los resultados del informe. Los del informe son los del notebook 04: P/R/F1 con IoU ≥ 0,5 y emparejamiento uno a uno.
