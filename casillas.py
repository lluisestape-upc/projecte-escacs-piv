"""Etapa 5: punto de apoyo, filtro espacial, casilla de cada pieza y matriz 8x8.

Convención del guion: la matriz es la de la imagen RECTIFICADA (512x512):
fila 0 = arriba, columna 0 = izquierda. NO intentamos saber qué lado es el de las blancas.
"""
import cv2
import numpy as np

RECT = 512
CASILLA = RECT // 8          # 64 px por casilla en la imagen rectificada


def punto_apoyo(cajas, alpha=0.15):
    """El centro de la caja NO sirve: por la perspectiva, la cabeza de una pieza alta cae sobre
    la casilla de detrás. La base sí está sobre su casilla. Cogemos el centro de abajo de la caja
    y lo subimos un poco (alpha * altura), porque la caja incluye algo de sombra/base."""
    b = np.asarray(cajas, np.float32).reshape(-1, 4)
    x = (b[:, 0] + b[:, 2]) / 2
    y = b[:, 3] - alpha * (b[:, 3] - b[:, 1])
    return np.stack([x, y], 1)


def dentro_del_tablero(puntos, esquinas, tolerancia_px=0.0):
    """True si el punto cae dentro del cuadrilátero del tablero (o a menos de tolerancia_px del borde).
    Es el FILTRO ESPACIAL: quita las piezas comidas que están en la mesa, fuera del tablero."""
    cnt = np.asarray(esquinas, np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(cnt, (float(x), float(y)), True) >= -tolerancia_px
                     for x, y in puntos], bool)


def a_rectificada(puntos, H):
    """Homografía en coordenadas homogéneas: [u v w] = H [x y 1], y luego (u/w, v/w)."""
    if len(puntos) == 0:
        return np.zeros((0, 2), np.float32)
    return cv2.perspectiveTransform(np.asarray(puntos, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)


def casilla_de(puntos_rect, tolerancia=0.25):
    """(fila, columna) de 0 a 7. Si el punto se sale del tablero menos de `tolerancia` casillas
    lo metemos en la del borde (errores pequeños de la homografía); si se sale más -> -1 (fuera)."""
    fc = np.floor(puntos_rect[:, ::-1] / CASILLA).astype(int)        # (u, v) -> (fila, columna)
    fuera = (puntos_rect < -tolerancia * CASILLA) | (puntos_rect > RECT + tolerancia * CASILLA)
    fc = np.clip(fc, 0, 7)
    fc[fuera.any(1)] = -1
    return fc


def construir_matriz(fc, codigos, puntuaciones):
    """Rellena la matriz 8x8. CONFLICTOS (dos piezas en la misma casilla): gana la de más
    puntuación; la otra se mueve a una casilla vecina libre (arriba/abajo/izq/der) y si no hay
    ninguna, se descarta. Devuelve la matriz y un registro de lo que ha pasado."""
    matriz = np.full((8, 8), "--", dtype=object)          # "--" = casilla vacía
    mejor = np.full((8, 8), -1.0)
    registro, perdedoras = [], []
    for i in map(int, np.argsort(-np.asarray(puntuaciones))):
        f, c = map(int, fc[i])
        if f < 0:
            registro.append(("fuera", i))
        elif mejor[f, c] < 0:
            matriz[f, c], mejor[f, c] = codigos[i], puntuaciones[i]
        else:
            perdedoras.append(i)
            registro.append(("conflicto", i, (f, c)))
    for i in perdedoras:
        f, c = map(int, fc[i])
        for df, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            ff, cc = f + df, c + dc
            if 0 <= ff < 8 and 0 <= cc < 8 and mejor[ff, cc] < 0:
                matriz[ff, cc], mejor[ff, cc] = codigos[i], puntuaciones[i]
                registro.append(("movida", i, (f, c), (ff, cc)))
                break
        else:
            registro.append(("descartada", i, (f, c)))
    return matriz, registro


def matriz_a_texto(matriz):
    filas = ["    " + "  ".join(f"{c} " for c in range(8))]
    for f in range(8):
        filas.append(f"{f}  " + " ".join(f"{matriz[f, c]:>2}" for c in range(8)))
    return "\n".join(filas)
