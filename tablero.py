"""Etapa 3: localizar el tablero (el 8x8, SIN el marco) y rectificarlo con una homografía.

Cadena: reducir -> gris + desenfoque -> Canny -> Hough -> dos familias de rectas -> quitar repetidas
-> cuadriláteros candidatos (2 rectas de cada familia) -> puntuar -> homografía -> vista cenital 512x512.

Dos formas de puntuar los candidatos (es la comparación "configuración inicial vs variante"):
- 'area':          el cuadrilátero más grande (no mira si dentro hay un tablero)
- 'checker+ring':  el que más se parece a un tablero de ajedrez por dentro y en el que el patrón NO
                   sigue por fuera (si sigue, el cuadrilátero está desplazado)
"""
import itertools

import cv2
import numpy as np

RECT = 512           # lado de la imagen rectificada (cada casilla = 64 px)
PEQ = 32             # lado del warp rápido para puntuar candidatos (4 px por casilla)


# ------------------------------------------------------------------ 1. preprocesado
def reducir_a_ancho(img, ancho=640):
    """Hough no necesita 9 megapíxeles: a 640 px una casilla mide ~30 px y todo va ~20 veces más rápido."""
    s = ancho / img.shape[1]
    return cv2.resize(img, (ancho, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA), s


def mapa_bordes(peq_bgr, blur=5, bajo=50, alto=150):
    gris = cv2.cvtColor(peq_bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (blur, blur), 0)          # quita ruido y la textura de la madera
    return gris, cv2.Canny(gris, bajo, alto)                 # bordes con doble umbral (histéresis)


# ------------------------------------------------------------------ 2. rectas de Hough y dos familias
def rectas_hough(bordes, umbral=30, max_rectas=300):
    L = cv2.HoughLines(bordes, 1, np.pi / 180, umbral)       # resolución: 1 px y 1 grado
    if L is None:
        return np.zeros((0, 2), np.float32)
    return L[:max_rectas, 0, :]          # (N, 2): rho, theta. OpenCV las devuelve ordenadas por votos


def separar_dos_familias(rectas, iters=20):
    """k-means con 2 grupos sobre el ángulo DOBLADO (cos 2θ, sin 2θ): así θ=1° y θ=179°
    (que son casi la misma dirección) quedan juntas."""
    v = np.stack([np.cos(2 * rectas[:, 1]), np.sin(2 * rectas[:, 1])], 1)
    c = np.stack([v[0], v[np.argmin(v @ v[0])]])        # semillas: la más votada y la más distinta a ella
    for _ in range(iters):
        lab = np.argmax(v @ c.T, 1)                      # asignar cada recta al centro más parecido
        if lab.min() == lab.max():
            break
        c = np.stack([v[lab == k].mean(0) for k in (0, 1)])      # recalcular los centros
        c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
    return rectas[lab == 0], rectas[lab == 1]


def normal_media(rectas):
    """Dirección normal media de una familia (también con el truco del ángulo doble)."""
    a = np.arctan2(np.sin(2 * rectas[:, 1]).mean(), np.cos(2 * rectas[:, 1]).mean()) / 2
    return np.array([np.cos(a), np.sin(a)])


def posiciones(rectas, centro, n):
    """Dónde corta cada recta a la recta que pasa por el centro de la imagen en la dirección n
    (sirve para ordenar las rectas de una familia y medir la distancia entre ellas)."""
    u = np.stack([np.cos(rectas[:, 1]), np.sin(rectas[:, 1])], 1)
    return (rectas[:, 0] - u @ centro) / (u @ n)


def quitar_repetidas(rectas, pos, min_sep=8):
    """Supresión de no-máximos: un mismo borde da varias rectas casi iguales. Recorremos las rectas
    de más a menos votada y aceptamos una solo si está a más de min_sep px de todas las aceptadas."""
    keep = []
    for i in range(len(rectas)):
        if all(abs(pos[i] - pos[k]) >= min_sep for k in keep):
            keep.append(i)
    keep = np.array(sorted(keep, key=lambda i: pos[i]))
    return rectas[keep], pos[keep]


def interseccion(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:                    # paralelas
        return None
    return np.linalg.solve(A, [r1, r2])


# ------------------------------------------------------------------ 3. candidatos y puntuación
def ordenar_esquinas(pts):
    """Ordena 4 puntos como TL, TR, BR, BL (arriba-izq, arriba-der, abajo-der, abajo-izq)."""
    pts = np.asarray(pts, np.float32)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                   # orden angular (horario en coordenadas de imagen)
    return np.roll(pts, -np.argmin(pts.sum(1)), axis=0)   # empezar por TL = mínimo x+y


def cuadrado_destino(lado):
    return np.float32([[0, 0], [lado, 0], [lado, lado], [0, lado]])


AJEDREZ = np.where(np.add.outer(np.arange(8), np.arange(8)) % 2 == 0, 1.0, -1.0)    # patrón +1/-1 ideal


def puntuacion_ajedrez(warp):
    """warp PEQxPEQ en gris dividido en 8x8 celdas. Tres ingredientes:
    - alternancia: fracción de celdas cuyo claro/oscuro sigue el patrón (0 = nada, 1 = perfecto)
    - contraste: diferencia media entre celdas "claras" y "oscuras"
    - dispersión: cuánto varía el gris DENTRO de cada celda (alta si la rejilla no coincide con las casillas)
    Usamos medianas para que las piezas, que tapan parte de las casillas, molesten menos."""
    k = warp.shape[0] // 8
    celdas = warp.reshape(8, k, 8, k).transpose(0, 2, 1, 3).reshape(8, 8, -1)
    m = np.median(celdas, axis=2)
    alternancia = abs((np.sign(m - np.median(m)) * AJEDREZ).mean())
    contraste = abs((m * AJEDREZ).mean()) * 2
    dispersion = np.median(celdas.std(axis=2)) + 5.0
    return alternancia * contraste / dispersion


def cuadrilateros_candidatos(fam_a, pos_a, fam_b, pos_b, shape, min_frac=0.15, max_rectas=20):
    """Todas las combinaciones (2 rectas de A) x (2 rectas de B) con un tamaño razonable."""
    h, w = shape[:2]

    def mas_votadas(fam, pos):                   # columna 2 = posición en el ranking de votos de Hough
        idx = np.sort(np.argsort(fam[:, 2])[:max_rectas])
        return fam[idx], pos[idx]
    fam_a, pos_a = mas_votadas(fam_a, pos_a)
    fam_b, pos_b = mas_votadas(fam_b, pos_b)
    min_d = min_frac * min(h, w)
    # tabla de cortes P[i, k] = recta i de A con recta k de B (se calcula una sola vez)
    P = np.full((len(fam_a), len(fam_b), 2), np.nan)
    for i, k in itertools.product(range(len(fam_a)), range(len(fam_b))):
        p = interseccion(fam_a[i, :2], fam_b[k, :2])
        if p is not None:
            P[i, k] = p
    ok = (P[..., 0] > -0.05 * w) & (P[..., 0] < 1.05 * w) & (P[..., 1] > -0.05 * h) & (P[..., 1] < 1.05 * h)
    pa = [(i, j) for i, j in itertools.combinations(range(len(fam_a)), 2) if pos_a[j] - pos_a[i] > min_d]
    pb = [(i, j) for i, j in itertools.combinations(range(len(fam_b)), 2) if pos_b[j] - pos_b[i] > min_d]
    for (i, j), (k, l) in itertools.product(pa, pb):
        if not (ok[i, k] and ok[i, l] and ok[j, l] and ok[j, k]):
            continue                                # alguna esquina cae fuera de la imagen
        quad = ordenar_esquinas([P[i, k], P[i, l], P[j, l], P[j, k]])
        if cv2.isContourConvex(quad.reshape(-1, 1, 2)):
            yield quad


def warp_con_anillo(gris_peq, quad):
    """Warp de (PEQ + 2k) x (PEQ + 2k): el cuadrilátero va al centro y alrededor queda UN anillo
    de una casilla de ancho con lo que hay justo fuera (para ver si el patrón sigue)."""
    k = PEQ // 8
    Hs = cv2.getPerspectiveTransform(quad, cuadrado_destino(PEQ) + k)
    n = PEQ + 2 * k
    return cv2.warpPerspective(gris_peq, Hs, (n, n), borderValue=0).astype(np.float32)


AJEDREZ10 = np.where(np.add.outer(np.arange(10), np.arange(10)) % 2 == 0, 1.0, -1.0)


def continuacion_anillo(grande):
    """0 si fuera del cuadrilátero el ajedrezado NO sigue (marco, mesa); ~1 si sigue por algún lado
    (el cuadrilátero está desplazado una fila/columna respecto al tablero de verdad)."""
    k = grande.shape[0] // 10
    celdas = grande.reshape(10, k, 10, k).transpose(0, 2, 1, 3).reshape(10, 10, -1)
    m = np.median(celdas, axis=2)
    sgn = np.sign(m - np.median(m[1:9, 1:9])) * AJEDREZ10
    fase = np.sign(sgn[1:9, 1:9].mean())          # qué color es "claro" en este tablero (+1 o -1)
    lados = [sgn[0, 1:9], sgn[9, 1:9], sgn[1:9, 0], sgn[1:9, 9]]
    return max(max(0.0, fase * lado.mean()) for lado in lados)


def puntuar(gris_peq, quad, modo):
    if modo == "area":
        return cv2.contourArea(quad)
    grande = warp_con_anillo(gris_peq, quad)
    k = PEQ // 8
    s = puntuacion_ajedrez(grande[k:-k, k:-k])    # el 8x8 de dentro
    if modo == "checker+ring":
        s *= 1.0 - continuacion_anillo(grande)
    return s


# ------------------------------------------------------------------ 4. ajuste fino (en unidades de casilla)
FINO = 8             # px por casilla en el warp del ajuste fino (el doble que PEQ/8)


def puntuacion_fina(gris, quad):
    """Como puntuar(..., 'checker+ring') pero con 8 px por casilla y medias en vez de medianas:
    así un desplazamiento pequeño de la rejilla SÍ cambia la puntuación."""
    n = 10 * FINO
    Hs = cv2.getPerspectiveTransform(np.float32(quad), cuadrado_destino(8 * FINO) + FINO)
    grande = cv2.warpPerspective(gris, Hs, (n, n), borderValue=0).astype(np.float32)
    dentro = grande[FINO:-FINO, FINO:-FINO]
    celdas = dentro.reshape(8, FINO, 8, FINO).transpose(0, 2, 1, 3).reshape(8, 8, -1)
    m = celdas.mean(axis=2)
    contraste = abs((m * AJEDREZ).mean()) * 2
    dispersion = celdas.std(axis=2).mean() + 5.0
    return contraste / dispersion * (1.0 - continuacion_anillo(grande))


def ajuste_fino(gris, quad, paso=0.125, max_d=1.25, iteraciones=2):
    """Mueve el cuadrilátero en fracciones de casilla y se queda con la posición que más parece un tablero.

    Trabajamos en 'unidades de casilla': (u, v) con u, v de 0 a 8 sobre el cuadrilátero inicial.
    El rectángulo [u0, u1] x [v0, v1] empieza en [0, 8] x [0, 8]. Movimientos que probamos:
    - cada lado por separado (u0, u1, v0 o v1), para quitar una franja del marco;
    - la rejilla entera en u o en v (los dos lados a la vez), para corregir un desplazamiento de una casilla.
    Cada movimiento va de -max_d a +max_d casillas en pasos de 'paso'. Repetimos todo 'iteraciones' veces."""
    Hinv = cv2.getPerspectiveTransform(cuadrado_destino(8), np.float32(quad))   # casillas -> píxeles

    def a_pixeles(r):
        u0, u1, v0, v1 = r
        pts = np.float32([[u0, v0], [u1, v0], [u1, v1], [u0, v1]]).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, Hinv).reshape(4, 2)

    rect = np.array([0.0, 8.0, 0.0, 8.0])
    mejor = puntuacion_fina(gris, a_pixeles(rect))
    movimientos = [np.array(m, float) for m in
                   ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1])]
    desplazamientos = np.arange(-max_d, max_d + 1e-9, paso)
    for _ in range(iteraciones):
        for mov in movimientos:
            rect_mejor = rect
            for d in desplazamientos:
                r = rect + d * mov
                if r[1] - r[0] < 6 or r[3] - r[2] < 6:          # no dejar que el tablero se encoja demasiado
                    continue
                sc = puntuacion_fina(gris, a_pixeles(r))
                if sc > mejor:
                    mejor, rect_mejor = sc, r
            rect = rect_mejor
    return a_pixeles(rect), float(mejor)


# ------------------------------------------------------------------ 5. función principal
def localizar_tablero(img_bgr, modo="checker+ring", ancho=640, umbral_hough=30, fino=False, debug=False):
    """Devuelve un dict con 'esquinas' (4, 2) TL,TR,BR,BL en píxeles ORIGINALES, 'H' (original -> 512x512)
    y 'score'; o None si no encuentra nada. Con fino=True aplica además el ajuste fino al ganador."""
    peq, s = reducir_a_ancho(img_bgr, ancho)
    gris, bordes = mapa_bordes(peq)
    rectas = rectas_hough(bordes, umbral_hough)
    if len(rectas) < 4:
        return None
    rectas = np.hstack([rectas, np.arange(len(rectas))[:, None]])     # 3a columna = ranking de votos
    fa, fb = separar_dos_familias(rectas)
    if len(fa) < 2 or len(fb) < 2:
        return None
    centro = np.array([peq.shape[1] / 2, peq.shape[0] / 2])
    na, nb = normal_media(fa), normal_media(fb)
    if abs(na @ nb) > np.cos(np.deg2rad(30)):                          # familias casi paralelas: algo va mal
        return None
    fa, pa = quitar_repetidas(fa, posiciones(fa, centro, na))
    fb, pb = quitar_repetidas(fb, posiciones(fb, centro, nb))
    mejor, mejor_q = -np.inf, None
    for q in cuadrilateros_candidatos(fa, pa, fb, pb, peq.shape):
        sc = puntuar(gris, q, modo)
        if sc > mejor:
            mejor, mejor_q = sc, q
    if mejor_q is None:
        return None
    quad_base = mejor_q
    if fino:
        mejor_q, mejor = ajuste_fino(cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY), mejor_q)
    esquinas = (mejor_q / s).astype(np.float32)                       # ¡volver a la escala original!
    H = cv2.getPerspectiveTransform(esquinas, cuadrado_destino(RECT))
    out = {"esquinas": esquinas, "H": H, "score": float(mejor)}
    if debug:
        out.update(peq=peq, bordes=bordes, rectas=rectas, fam_a=fa, fam_b=fb, quad_peq=mejor_q, quad_base=quad_base)
    return out


def rectificar(img_bgr, H, lado=RECT):
    return cv2.warpPerspective(img_bgr, H, (lado, lado))


def dibujar_rejilla(rect_img, color=(0, 0, 255), grosor=1):
    out = rect_img.copy()
    k = out.shape[0] // 8
    for i in range(9):
        cv2.line(out, (i * k, 0), (i * k, out.shape[0]), color, grosor)
        cv2.line(out, (0, i * k), (out.shape[1], i * k), color, grosor)
    return out


def dibujar_recta(img, rho, theta, color, grosor=1):
    a, b = np.cos(theta), np.sin(theta)
    x0, y0 = a * rho, b * rho
    cv2.line(img, (int(x0 - 3000 * b), int(y0 + 3000 * a)), (int(x0 + 3000 * b), int(y0 - 3000 * a)), color, grosor)
