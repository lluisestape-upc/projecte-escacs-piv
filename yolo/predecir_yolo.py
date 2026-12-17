"""Etapa 4, paso 3: guardar las detecciones de val y test en un fichero pequeño.

Predecimos con un umbral de confianza MUY bajo (0.01) y con varios IoU de NMS. Así, en el
notebook 04 (en cualquier ordenador, sin GPU ni ultralytics) podemos ELEGIR el umbral de
confianza y el de NMS mirando validación, y evaluar test una sola vez con el elegido.

- Se predice sobre las copias de 1280 px de data/yolo (así en el PC de la GPU no hacen falta las
  originales) y las cajas se pasan a píxeles ORIGINALES multiplicando por ancho_original / 1280,
  que es lo que necesita la etapa 5 (recortar de la original y aplicar la homografía).
- Resultado: outputs/detecciones_yolo.pkl  (unos pocos MB) -> es lo que hay que traerse.

Uso:  python yolo/predecir_yolo.py [ruta/a/best.pt]
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils import cargar_particion  # noqa: E402

pesos = sys.argv[1] if len(sys.argv) > 1 else ROOT / "outputs" / "yolo" / "pieza_n_1024" / "weights" / "best.pt"
modelo = YOLO(str(pesos))
df_img, _, _ = cargar_particion()
df_img = df_img[df_img.split.isin(["val", "test"])]

det = {"pesos": str(pesos), "imgsz": 1024, "conf_min": 0.01, "por_nms": {}}
for nms in [0.4, 0.5, 0.6, 0.7]:
    t = time.time()
    res = {}
    for _, im in df_img.iterrows():
        copia = ROOT / "data" / "yolo" / "images" / im.split / f"{Path(im.file_name).stem}.jpg"
        r = modelo.predict(str(copia), imgsz=1024, conf=0.01, iou=nms, max_det=300, verbose=False)[0]
        escala = max(im.width, im.height) / max(r.orig_shape)                         # 3024 / 1280
        res[im.file_name] = {"cajas": r.boxes.xyxy.cpu().numpy().astype(np.float32) * escala,  # x0,y0,x1,y1 px originales
                             "conf": r.boxes.conf.cpu().numpy().astype(np.float32)}
    det["por_nms"][nms] = res
    print(f"NMS {nms}: {len(res)} imágenes en {time.time() - t:.0f} s")

salida = ROOT / "outputs" / "detecciones_yolo.pkl"
pickle.dump(det, open(salida, "wb"))
print("guardado", salida)
