"""Etapa 4, paso 1: pasar nuestras particiones (las del notebook 01) al formato que pide YOLO.

Formato YOLO:
    data/yolo/images/{train,val,test}/xxx.jpg
    data/yolo/labels/{train,val,test}/xxx.txt   -> una línea por pieza: "0 xc yc w h" (normalizado 0..1)
    data/yolo/data.yaml                         -> dónde están las carpetas y el nombre de la clase

Detalles:
- UNA sola clase ("pieza", id 0): el guion pide que el detector solo diga DÓNDE hay piezas;
  qué pieza es lo decide la CNN de la etapa 2.
- Usamos EXACTAMENTE la partición del notebook 01 (manifest.csv), no la que hiciera Roboflow:
  si no, el detector podría entrenar con fotos que luego usamos para validar o evaluar.
- Guardamos las fotos reducidas a 1280 px de lado (las originales son de 3024 px y pesan 1,8 GB):
  entrenar a 1024 con fotos de 3024 obliga a descomprimir JPEGs enormes en cada época, y es lento.
  Como las etiquetas van normalizadas (0..1), siguen valiendo después de reducir.

Uso (desde la carpeta del proyecto):  python yolo/exportar_yolo.py
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, cargar_particion  # noqa: E402

LADO = 1280
OUT = ROOT / "data" / "yolo"


def main(limite=None):
    df_img, df_ann, _ = cargar_particion()
    if limite:                                   # para probar rápido: python yolo/exportar_yolo.py 10
        df_img = df_img.groupby("split").head(limite)
    for split in ["train", "val", "test"]:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    n = 0
    for _, im in df_img.iterrows():
        img = cv2.imread(im.path)
        # comprobación: el tamaño leído tiene que ser el del manifest (si no, las cajas no cuadrarían)
        assert img.shape[:2] == (im.height, im.width), (im.file_name, img.shape, im.width, im.height)
        s = LADO / max(im.width, im.height)
        pequeña = cv2.resize(img, (round(im.width * s), round(im.height * s)), interpolation=cv2.INTER_AREA)
        nombre = Path(im.file_name).stem
        cv2.imwrite(str(OUT / "images" / im.split / f"{nombre}.jpg"), pequeña, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lineas = []
        for _, a in df_ann[df_ann.image_id == im.image_id].iterrows():
            xc, yc = (a.x + a.w / 2) / im.width, (a.y + a.h / 2) / im.height
            lineas.append(f"0 {xc:.6f} {yc:.6f} {a.w / im.width:.6f} {a.h / im.height:.6f}")
        (OUT / "labels" / im.split / f"{nombre}.txt").write_text("\n".join(lineas))
        n += 1
        if n % 100 == 0:
            print(n, "imágenes...")
    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: pieza\n")
    print("hecho:", n, "imágenes ->", OUT)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
