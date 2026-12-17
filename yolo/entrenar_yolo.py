"""Etapa 4, paso 2: ajuste fino (fine-tuning) de YOLOv8n a nuestra única clase "pieza".

- Pesos de partida: yolov8n.pt de Ultralytics, preentrenados en COCO (80 clases de objetos
  cotidianos; ninguna es "pieza de ajedrez" y NO se han entrenado con nuestro dataset).
  Fuente: https://github.com/ultralytics/ultralytics  (hay que citarlo en el informe).
- imgsz=1024: las piezas son pequeñas en la foto (mediana de 158 px de lado en la original de ~3000);
  a 640 quedarían de ~33 px y a 1024 de ~53 px. Es un compromiso con la memoria de la GPU.
- La validación que hace Ultralytics al final de cada época usa nuestra partición val.
  OJO: esos números (mAP...) son los de Ultralytics. Los que van al informe son los NUESTROS
  (notebook 04, emparejamiento uno a uno con IoU >= 0.5).

Uso:  python yolo/entrenar_yolo.py            (en el PC con la GPU)
      python yolo/entrenar_yolo.py --rapido   (prueba de 1 época para ver que todo funciona)
"""
import sys
from pathlib import Path

from ultralytics import YOLO

# A Windows els workers del DataLoader tornen a importar aquest fitxer: sense aquesta guarda es queda penjat.
if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent.parent
    rapido = "--rapido" in sys.argv

    # data.yaml lleva la ruta absoluta de la carpeta: la reescribimos con la de ESTE ordenador
    yolo_dir = ROOT / "data" / "yolo"
    (yolo_dir / "data.yaml").write_text(
        f"path: {yolo_dir.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: pieza\n")

    modelo = YOLO("yolov8n.pt")          # se descarga solo la primera vez
    modelo.train(
        data=str(ROOT / "data" / "yolo" / "data.yaml"),
        imgsz=1024,
        epochs=1 if rapido else 60,
        patience=15,                     # si en 15 épocas no mejora en val, para
        batch=8,                         # 8 GB de la 2060 Super: si da "CUDA out of memory", bajar a 4
        seed=42,
        workers=4,
        fliplr=0.5,
        flipud=0.0,                      # no hay piezas boca abajo
        project=str(ROOT / "outputs" / "yolo"),
        name="rapido" if rapido else "pieza_n_1024",
        exist_ok=True,
    )
    print("pesos guardados en", ROOT / "outputs" / "yolo" / ("rapido" if rapido else "pieza_n_1024") / "weights" / "best.pt")
