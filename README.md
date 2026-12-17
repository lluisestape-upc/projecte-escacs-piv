# Projecte d'escacs (PIV) · Pablo i Lluís

De la foto d'un tauler d'escacs a la matriu 8×8 de peces.

- **Memòria breu (lliurament):** [`MEMORIA.pdf`](MEMORIA.pdf) (font: [`MEMORIA.md`](MEMORIA.md)).
- **Informe complet**, amb tots els experiments: [`INFORME.md`](INFORME.md).

Resultat a test: F1 = 0,969 per peça (caixa + tipus + color) i 99,1 % de caselles correctes.

## Estructura

| fitxer / carpeta | què hi ha |
|---|---|
| `utils.py` | rutes, llavor 42, càrrega de la partició, retall *letterbox*, la CNN i com classificar caixes |
| `tablero.py` | etapa 3: Canny, Hough, dues famílies, candidats, puntuació `checker+ring`, ajust fi, homografia |
| `metricas.py` | les nostres mètriques: IoU, emparellament u a u, P/R/F1 amb agregació global |
| `casillas.py` | etapa 5: punt de suport, filtre espacial, casella i matriu 8×8 amb conflictes |
| `sistema.py` | etapa 5: el sistema per a una imatge, les taules i el desglossament d'errors, la figura final |
| `yolo/` | etapa 4: exportar les dades a format YOLO, entrenar (GPU) i predir |
| `notebooks/01_dades.ipynb` | etapa 1: dataset, grups, partició 14/3/3, comprovacions |
| `notebooks/02_classificador.ipynb` | etapa 2: CNN inicial, augment de dades, 64 vs 96 px, test |
| `notebooks/03_tauler.ipynb` | etapa 3: histogrames, pas a pas, `area` vs `checker+ring` vs ajust fi, perfils i DFT, test |
| `notebooks/04_detector.ipynb` | etapa 4: llindars de confiança i NMS amb validació, test, galeria d'errors |
| `notebooks/05_sistema.ipynb` | etapa 5: α i tolerància, les quatre taules, propagació d'errors, matrius finals |
| `outputs/figures/` | totes les figures de l'informe |
| `outputs/models/` | CNN entrenades (`cnn_final.pt` és la triada) |
| `revision_intermedia/` | el que vam ensenyar a la revisió intermèdia |
| `notebooks/antics_castella/` | versions antigues dels notebooks 01–02 (en castellà), només de referència |

## Com executar-ho

1. Dataset de Roboflow (CC BY 4.0) a `data/raw/train/` (imatges + `_annotations.coco.json`).
2. Executar els notebooks **en ordre** (01 → 05) des de la carpeta `notebooks/`. Cada notebook llegeix el que han guardat
   els anteriors (partició, models, llindars, veredictes del tauler).
3. El detector s'entrena a part amb GPU: `python yolo/exportar_yolo.py`, `python yolo/entrenar_yolo.py`,
   `python yolo/predecir_yolo.py` (vegeu `yolo/INSTRUCCIONES.md`). Genera `outputs/detecciones_yolo.pkl`, que fan servir
   els notebooks 04 i 05.

Llibreries: Python 3.11, PyTorch, OpenCV, NumPy, scikit-learn, pandas, matplotlib; per al detector, `ultralytics`.
