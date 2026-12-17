"""Funciones que usamos en varios notebooks.

Lo ponemos aquí para no copiar y pegar: sobre todo la función de recorte, que el guion
pide que sea LA MISMA en la etapa 2 (entrenar la CNN) y en la etapa 5 (clasificar detecciones).
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ rutas y semilla
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "train"          # las imágenes tal cual vienen de Roboflow (no se tocan)
SPLITS = ROOT / "data" / "splits"              # manifest.csv, annotations.csv
CROPS = ROOT / "data" / "crops"                # recortes .npz (se pueden borrar y regenerar)
FIG = ROOT / "outputs" / "figures"
MODELS = ROOT / "outputs" / "models"
for p in (SPLITS, CROPS, FIG, MODELS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------ clases
# Códigos de las diapositivas: tipo + color. R=rey, D=dama, T=torre, A=alfil, C=caballo, P=peón; B=blanca, N=negra
TIPO = {"king": "R", "queen": "D", "rook": "T", "bishop": "A", "knight": "C", "pawn": "P"}
COLOR = {"white": "B", "black": "N"}


def nombre_a_codigo(name):
    """'black-bishop' -> 'AN'"""
    color, tipo = name.split("-")
    return TIPO[tipo] + COLOR[color]


def cargar_particion():
    """Lee lo que guardamos en el notebook 01."""
    df_img = pd.read_csv(SPLITS / "manifest.csv")
    df_ann = pd.read_csv(SPLITS / "annotations.csv")
    df_img["path"] = df_img["file_name"].map(lambda f: str(RAW / f))   # ruta de ESTE ordenador
    codes = json.load(open(SPLITS / "classes.json"))
    return df_img, df_ann, codes


def cajas_xyxy(df):
    """COCO guarda las cajas como [x, y, ancho, alto]; nosotros trabajamos con [x0, y0, x1, y1]."""
    b = df[["x", "y", "w", "h"]].to_numpy(np.float32)
    return np.c_[b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]


# ------------------------------------------------------------------ recorte (etapa 2 y etapa 5)
def recorte_letterbox(img_bgr, caja, size=64, margen=0.10):
    """Recorta una caja de la imagen ORIGINAL y la deja en size x size sin deformarla.

    1. Amplía la caja un `margen` (10%) por cada lado, para no cortar la pieza justo por el borde.
    2. La hace cuadrada (lado = el mayor de ancho/alto) centrada en la caja -> no se deforma.
    3. Si se sale de la imagen, rellena con gris (114) en vez de recortar menos.
    4. Redimensiona a size x size con INTER_AREA (la buena para reducir) y la pasa a RGB.
    """
    x0, y0, x1, y1 = caja
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lado = max(w, h) * (1 + 2 * margen)
    a0, b0 = int(round(cx - lado / 2)), int(round(cy - lado / 2))
    a1, b1 = a0 + int(round(lado)), b0 + int(round(lado))
    H, W = img_bgr.shape[:2]
    out = np.full((b1 - b0, a1 - a0, 3), 114, np.uint8)
    # parte de la caja cuadrada que sí está dentro de la imagen
    ia0, ib0, ia1, ib1 = max(a0, 0), max(b0, 0), min(a1, W), min(b1, H)
    if ia1 > ia0 and ib1 > ib0:
        out[ib0 - b0:ib1 - b0, ia0 - a0:ia1 - a0] = img_bgr[ib0:ib1, ia0:ia1]
    out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ dibujo
def dibujar_cajas(img_bgr, cajas, textos=None, color=(0, 255, 0)):
    vis = img_bgr.copy()
    g = max(2, img_bgr.shape[1] // 500)
    for i, (x0, y0, x1, y1) in enumerate(np.asarray(cajas, int)):
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, g)
        if textos is not None:
            cv2.putText(vis, str(textos[i]), (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, img_bgr.shape[1] / 1200, color, g)
    return vis


# ------------------------------------------------------------------ CNN (etapa 2, y se reutiliza en la etapa 5)
import torch
import torch.nn as nn


class CNN(nn.Module):
    """4 bloques Conv(3x3) + BatchNorm + ReLU + MaxPool, luego media global (GAP) y una capa lineal.
    Con GAP la red acepta recortes de 64 o de 96 sin cambiar nada."""

    def __init__(self, n_clases=12, canales=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        capas, cin = [], 3
        for cout in canales:
            capas += [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2)]
            cin = cout
        self.features = nn.Sequential(*capas)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(cin, n_clases)

    def forward(self, x):
        x = self.gap(self.features(x)).flatten(1)
        return self.fc(self.drop(x))


def a_tensor(x_uint8):
    """(N, S, S, 3) uint8 RGB  ->  (N, 3, S, S) float, centrado en 0."""
    x = torch.from_numpy(np.ascontiguousarray(x_uint8)).permute(0, 3, 1, 2).float() / 255.0
    return (x - 0.5) / 0.25


@torch.no_grad()
def predecir_proba(modelo, X_uint8, batch=512):
    modelo.eval()
    out = [torch.softmax(modelo(a_tensor(X_uint8[i:i + batch])), 1) for i in range(0, len(X_uint8), batch)]
    return torch.cat(out).numpy() if out else np.zeros((0, modelo.fc.out_features), np.float32)


def cargar_cnn(path):
    info = torch.load(path, map_location="cpu", weights_only=False)
    modelo = CNN(len(info["codes"]), tuple(info["canales"]))
    modelo.load_state_dict(info["state_dict"])
    modelo.eval()
    return modelo, info


def clasificar_cajas(modelo, info, img_bgr, cajas):
    """Etapa 5: recorta cada caja con la MISMA función y parámetros del entrenamiento y la clasifica.
    Devuelve (etiquetas, probabilidad de la clase elegida)."""
    if len(cajas) == 0:
        return np.zeros(0, int), np.zeros(0)
    X = np.stack([recorte_letterbox(img_bgr, c, info["size"], info["margen"]) for c in cajas])
    p = predecir_proba(modelo, X)
    return p.argmax(1), p.max(1)
