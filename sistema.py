"""Etapa 5: el sistema complet per a una imatge, l'avaluació de les variants i l'anàlisi d'errors.

Ordre (el que demana el guió):
1. detectar les peces a la imatge SENCERA (les caixes ja venen fetes del detector, etapa 4);
2. localitzar el tauler (etapa 3) i, per a cada caixa, calcular un punt de suport a prop de la base;
3. filtre espacial: ens quedem amb les caixes amb el punt de suport dins del quadrilàter del tauler;
4. retallar les caixes conservades de la imatge ORIGINAL i classificar-les amb la CNN (etapa 2);
5. passar els punts de suport per la homografia -> casella -> matriu 8x8 (amb una política de conflictes).
"""
import pickle

import cv2
import matplotlib.pyplot as plt
import numpy as np

import casillas as G
import metricas as M
import tablero as T
from utils import ROOT, clasificar_cajas, cargar_particion

OUT = ROOT / "outputs"


# ------------------------------------------------------------------ taulers (són lents: es guarden)
def taulers_del_split(split, df_img=None):
    """Localitza el tauler (mètode final: checker+ring + ajust fi) a totes les imatges d'un split.
    Tarda ~4 s per imatge, per això es guarda a outputs/taulers_<split>.pkl i es reutilitza."""
    cache = OUT / f"taulers_{split}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    if df_img is None:
        df_img, _, _ = cargar_particion()
    res = {}
    for _, im in df_img[df_img.split == split].iterrows():
        r = T.localizar_tablero(cv2.imread(im.path), "checker+ring", fino=True)
        res[im.file_name] = None if r is None else {"esquinas": r["esquinas"], "H": r["H"]}
    pickle.dump(res, open(cache, "wb"))
    return res


# ------------------------------------------------------------------ el sistema per a UNA imatge
def analitzar_imatge(img_bgr, cajas, conf_det, tauler, cnn, info_cnn, alpha=0.15, tol_px=0.0):
    """cajas/conf_det: deteccions a la imatge SENCERA (píxels originals). tauler: dict amb 'esquinas' i 'H'
    (o None). Retorna tot el que és intermedi, perquè cada taula de l'informe mesura una etapa diferent."""
    cajas = np.asarray(cajas, np.float32).reshape(-1, 4)
    conf_det = np.asarray(conf_det, np.float32)
    suport = G.punto_apoyo(cajas, alpha)
    if tauler is not None:
        dins = G.dentro_del_tablero(suport, tauler["esquinas"], tol_px)
    else:
        dins = np.ones(len(cajas), bool)          # sense tauler no es pot filtrar: ens quedem amb tot
    etiquetes, prob_cls = clasificar_cajas(cnn, info_cnn, img_bgr, cajas[dins])
    out = {"cajas": cajas, "conf_det": conf_det, "tauler": tauler, "suport": suport, "dins": dins,
           "etiquetes": etiquetes, "prob_cls": prob_cls, "matriu": None, "registre": [], "fc": None}
    if tauler is not None and dins.any():
        fc = G.casilla_de(G.a_rectificada(suport[dins], tauler["H"]))
        codis = [info_cnn["codes"][e] for e in etiquetes]
        out["fc"] = fc
        # la confiança del detector i la del classificador es guarden SEPARADES; el producte
        # només s'usa per decidir qui guanya quan dues peces cauen a la mateixa casella
        out["matriu"], out["registre"] = G.construir_matriz(fc, codis, conf_det[dins] * prob_cls)
    elif tauler is not None:
        out["matriu"] = np.full((8, 8), "--", dtype=object)
    return out


# ------------------------------------------------------------------ triar alpha amb les caixes ANOTADES
def errors_alpha(cajas_gt, tauler, alpha):
    """Amb les caixes anotades, dues peces mai comparteixen casella i cap és fora del tauler.
    Com més punts fora o més col·lisions, pitjor està posat el punt de suport."""
    sp = G.punto_apoyo(cajas_gt, alpha)
    dins = G.dentro_del_tablero(sp, tauler["esquinas"])
    fc = G.casilla_de(G.a_rectificada(sp[dins], tauler["H"]))
    fc = fc[fc[:, 0] >= 0]
    n_conflictes = len(fc) - len({tuple(x) for x in fc})
    return {"fora": int((~dins).sum()), "conflictes": int(n_conflictes)}


# ------------------------------------------------------------------ files per a les mètriques
def files_avaluacio(out, cajas_gt, etiq_gt):
    """Tres variants amb el MATEIX detector i els mateixos llindars: sense filtre, amb filtre i sistema complet."""
    d = out["dins"]
    sense = {"cajas_pred": out["cajas"], "conf_pred": out["conf_det"], "cajas_gt": cajas_gt}
    amb = {"cajas_pred": out["cajas"][d], "conf_pred": out["conf_det"][d], "cajas_gt": cajas_gt}
    complet = {**amb, "etiq_pred": np.asarray(out["etiquetes"]), "etiq_gt": np.asarray(etiq_gt)}
    return sense, amb, complet


def cnn_sobre_deteccions(files_complet, iou_min=0.5):
    """La CNN avaluada només en les deteccions conservades que s'emparellen (SENSE mirar la classe)
    amb una anotació."""
    y_real, y_pred = [], []
    for d in files_complet:
        m = M.emparejar(d["cajas_pred"], d["conf_pred"], d["cajas_gt"], iou_min)
        for p, g, _ in m["parejas"]:
            y_pred.append(d["etiq_pred"][p])
            y_real.append(d["etiq_gt"][g])
    return np.array(y_real, int), np.array(y_pred, int)


# ------------------------------------------------------------------ propagació d'errors
def desglossament_errors(out, cajas_gt, etiq_gt, iou_min=0.5):
    """A quina etapa es perd cada peça anotada, i què passa amb els falsos positius del detector."""
    m = M.emparejar(out["cajas"], out["conf_det"], cajas_gt, iou_min)
    det_de_gt = {int(g): int(p) for p, g, _ in m["parejas"]}
    pos_conservada = {int(p): j for j, p in enumerate(np.flatnonzero(out["dins"]))}
    c = {"no detectada": 0, "treta pel filtre": 0, "mal classificada": 0, "correcta": 0}
    for g in range(len(cajas_gt)):
        if g not in det_de_gt:
            c["no detectada"] += 1
        elif det_de_gt[g] not in pos_conservada:
            c["treta pel filtre"] += 1
        elif out["etiquetes"][pos_conservada[det_de_gt[g]]] != etiq_gt[g]:
            c["mal classificada"] += 1
        else:
            c["correcta"] += 1
    fp = set(range(len(out["cajas"]))) - set(det_de_gt.values())
    c["FP trets pel filtre"] = sum(1 for p in fp if not out["dins"][p])
    c["FP que queden"] = sum(1 for p in fp if out["dins"][p])
    return c


# ------------------------------------------------------------------ avaluació sobre les 64 caselles
def matriu_referencia(cajas_gt, etiq_gt, tauler, codes, alpha=0.15):
    """Matriu 8x8 de REFERÈNCIA: les caixes ANOTADES (amb la seva classe) passades per la mateixa
    homografia i el mateix punt de suport. Així comparem detector + classificador + assignació amb el que
    hauria de sortir. Atenció: fa servir el NOSTRE tauler, per tant no mesura els errors del tauler
    (aquests es valoren a part amb C/P/I)."""
    sp = G.punto_apoyo(cajas_gt, alpha)
    fc = G.casilla_de(G.a_rectificada(sp, tauler["H"]))
    matriu, _ = G.construir_matriz(fc, [codes[e] for e in etiq_gt], np.ones(len(fc)))
    return matriu


def comparar_matrius(pred, ref):
    """Compta per caselles: encertades (totes 64), ocupades a la referència i encertades, buides que el
    sistema omple, i si el tauler sencer és perfecte."""
    pred, ref = np.asarray(pred), np.asarray(ref)
    ocup = ref != "--"
    return {"caselles_ok": int((pred == ref).sum()),
            "ocupades": int(ocup.sum()), "ocupades_ok": int((pred == ref)[ocup].sum()),
            "buides": int((~ocup).sum()), "buides_omplertes": int((pred != "--")[~ocup].sum()),
            "perfecte": bool((pred == ref).all())}


# ------------------------------------------------------------------ figura final
def dibuixar_resultat(img_bgr, out, codis, titol="", path=None):
    """Original amb caixes (verd = conservada, vermell = treta pel filtre) | rectificada amb reixa i
    punts de suport | matriu 8x8 (fila 0 a dalt, columna 0 a l'esquerra)."""
    fig, ax = plt.subplots(1, 3, figsize=(19, 6))
    vis = img_bgr.copy()
    g = max(2, img_bgr.shape[1] // 400)
    if out["tauler"] is not None:
        cv2.polylines(vis, [out["tauler"]["esquinas"].astype(np.int32).reshape(-1, 1, 2)], True, (255, 0, 0), g)
    j = 0
    for i, (b, conserva) in enumerate(zip(out["cajas"].astype(int), out["dins"])):
        col = (0, 200, 0) if conserva else (0, 0, 255)
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, g)
        cv2.circle(vis, tuple(int(v) for v in out["suport"][i]), 2 * g, (255, 0, 255), -1)
        if conserva:
            cv2.putText(vis, codis[out["etiquetes"][j]], (int(b[0]), int(b[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, img_bgr.shape[1] / 1500, col, g)
            j += 1
    ax[0].imshow(vis[..., ::-1]); ax[0].set_title(titol)
    if out["tauler"] is not None:
        rect = T.dibujar_rejilla(T.rectificar(img_bgr, out["tauler"]["H"]), (0, 255, 0), 2)
        pts = G.a_rectificada(out["suport"][out["dins"]], out["tauler"]["H"])
        ax[1].imshow(rect[..., ::-1])
        if len(pts):
            ax[1].plot(pts[:, 0], pts[:, 1], "m.", ms=12)
        ax[1].set_xlim(0, T.RECT); ax[1].set_ylim(T.RECT, 0)
        ax[1].set_title("rectificada + punts de suport")
        ax[2].imshow(np.where(np.add.outer(np.arange(8), np.arange(8)) % 2, 0.75, 0.95), cmap="gray", vmin=0, vmax=1)
        for f in range(8):
            for c in range(8):
                if out["matriu"][f, c] != "--":
                    ax[2].text(c, f, out["matriu"][f, c], ha="center", va="center", fontsize=13,
                               color="k" if out["matriu"][f, c][1] == "N" else "tab:blue")
        ax[2].set_xticks(range(8)); ax[2].set_yticks(range(8))
        ax[2].set_title("matriu 8x8 (fila 0 a dalt, columna 0 a l'esquerra)")
    else:
        ax[1].set_title("tauler NO localitzat"); ax[2].set_title("sense matriu")
    for a in ax[:2]:
        a.axis("off")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=70)
    return fig
