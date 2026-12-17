"""Nuestras métricas de detección (etapas 4 y 5). Cajas en formato [x0, y0, x1, y1].

El guion pide calcularlas nosotros (no fiarnos de las de Ultralytics):
- una predicción es correcta (TP) si tiene IoU >= 0.5 con una anotación,
- emparejamiento UNO A UNO: cada anotación se puede usar una sola vez,
- las predicciones que sobran son FP y las anotaciones sin pareja son FN.
"""
import numpy as np


def iou_matriz(a, b):
    """IoU de todas las cajas de a contra todas las de b -> matriz (len(a), len(b))."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def emparejar(cajas_pred, conf_pred, cajas_gt, iou_min=0.5, etiq_pred=None, etiq_gt=None):
    """Emparejamiento voraz por confianza: la predicción más segura escoge primero la anotación
    LIBRE con la que tiene más IoU. Si se pasan etiquetas, solo puede emparejar con la misma clase
    (eso es lo que se usa para evaluar el sistema completo en la etapa 5)."""
    cajas_pred = np.asarray(cajas_pred).reshape(-1, 4)
    cajas_gt = np.asarray(cajas_gt).reshape(-1, 4)
    parejas = []
    if len(cajas_pred) and len(cajas_gt):
        ious = iou_matriz(cajas_pred, cajas_gt)
        usada = np.zeros(len(cajas_gt), bool)
        for p in np.argsort(-np.asarray(conf_pred), kind="stable"):
            cand = ious[p].copy()
            cand[usada] = -1
            if etiq_pred is not None:
                cand[np.asarray(etiq_gt) != etiq_pred[p]] = -1
            g = int(np.argmax(cand))
            if cand[g] >= iou_min:
                usada[g] = True
                parejas.append((int(p), g, float(cand[g])))
    tp = len(parejas)
    return {"tp": tp, "fp": len(cajas_pred) - tp, "fn": len(cajas_gt) - tp, "parejas": parejas}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"P": p, "R": r, "F1": f, "TP": tp, "FP": fp, "FN": fn}


def evaluar_detecciones(lista, iou_min=0.5, con_etiquetas=False):
    """lista: un dict por imagen con cajas_pred, conf_pred, cajas_gt (y etiq_pred, etiq_gt).
    Sumamos TP, FP y FN de TODAS las imágenes y luego calculamos P/R/F1 (agregación global)."""
    tp = fp = fn = 0
    for d in lista:
        m = emparejar(d["cajas_pred"], d["conf_pred"], d["cajas_gt"], iou_min,
                      d.get("etiq_pred") if con_etiquetas else None,
                      d.get("etiq_gt") if con_etiquetas else None)
        tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]
    return prf(tp, fp, fn)
