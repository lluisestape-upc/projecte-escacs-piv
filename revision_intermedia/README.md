# Revisió intermèdia

**Autors:** Pablo i Lluís

Aquesta carpeta conté només el que demana la revisió intermèdia (apartat 10 del guió):

| Què demanen | On és |
|---|---|
| Partició per grups, distribucions i verificació de coordenades | `01_dades.ipynb` |
| Primera CNN de classificació, corbes d'aprenentatge i alguns errors | `02_classificador.ipynb` |
| Estat de la localització del tauler | `03_tauler.ipynb` |
| Decisions de resolució, dificultats i pla | aquest README (i el final de cada notebook) |

Els notebooks fan servir `utils.py` i `tablero.py` de la carpeta de dalt, les dades de `data/` i el model ja entrenat
`outputs/models/cnn_base64.pt` (no tornen a entrenar).

**Ordre per ensenyar-ho:** 01 → 02 → 03 → README.

---

## 1. Dades i partició

- Dataset *Chess Pieces* de Roboflow, versió 2 (llicència CC BY 4.0): 2077 imatges, 43.142 caixes, 12 classes, 20 grups.
- Partició **per grups** 14 / 3 / 3 amb llavor 42. Les fotos d'un mateix grup s'assemblen molt; si les repartíssim per
  imatge, val i test tindrien fotos gairebé iguals a train i els resultats sortirien massa bons.
  - train: 1445 imatges / 29.535 peces · val: 316 / 7330 · test: 316 / 6277
- Hem comprovat les mides reals de les imatges i hem dibuixat les caixes sobre fotos de cada partició.
- Totes les decisions es prenen amb validació. **El test encara no l'hem fet servir.**

## 2. Primera CNN

- Entrada: retall quadrat de cada peça (sense deformar-la), a 64×64.
- Xarxa petita: 4 blocs [Conv + BatchNorm + ReLU + MaxPool] → mitjana per canal → Dropout → 12 sortides (~100.000 variables).
- Ens quedem amb l'època amb millor macro-F1 de validació.
- Validació: accuracy 0,978, macro-F1 0,967. Gairebé tots els errors són de **tipus** (cavall → torre, peó → torre); el color gairebé no falla.

## 3. Tauler

- Canny → Hough → dues famílies de rectes → quadrilàters candidats → triar el millor → homografia a 512×512.
- 20 imatges de validació fixades abans de provar res. Veredictes mirant les imatges:

| | Correcte | Parcial | Incorrecte |
|---|---|---|---|
| Configuració inicial (quadrilàter més gran) | 0 | 2 | 18 |
| Variant (patró d'escacs + franja de fora) | 11 | 6 | 3 |

## 4. Decisions de resolució

| On | Resolució | Per què |
|---|---|---|
| Buscar el tauler | foto a **640 px** d'amplada | per trobar rectes llargues no cal més detall i va molt més ràpid |
| Puntuar candidats | **32×32** (4 px per casella) | es proven milers de quadrilàters per foto, ha de ser ràpid |
| Tauler redreçat | **512×512** (64 px per casella) | múltiple de 8, caselles senceres |
| Retalls per a la CNN | **64×64** | una peça fa ~160 px a la foto; 64 n'hi ha prou i entrena ràpid amb CPU (provarem 96) |
| Detector YOLO (etapa 4) | **1024 px** | a 640 una peça quedaria de ~33 px; a 1024, de ~53 px |

## 5. Dificultats

- El **marc del tauler** té una línia negra fina al voltant del 8×8 que confon la detecció de rectes.
- La **moqueta de quadres** també sembla un tauler.
- **No tenim GPU** en aquest ordinador: entrenar i buscar el tauler va lent.
- La **validació oscil·la** bastant d'una època a l'altra (només són 3 grups).
- **Classes desequilibrades** (molts peons, poques dames) → mirem macro-F1.
- Les **peces capturades** de fora del tauler no estan anotades; les haurem de descartar a l'etapa 5.

## 6. Pla per acabar

1. **Etapa 2:** provar augment de dades i retalls de 96 px, decidir amb validació, i avaluar en test una vegada.
2. **Etapa 3:** ajust fi del quadrilàter, perfils i DFT, i avaluació a 20 imatges de test.
3. **Etapa 4:** detector YOLOv8n preentrenat (Ultralytics, COCO) amb una sola classe "peça", entrenat amb GPU;
   llindars triats amb validació; precisió, record i F1 calculats per nosaltres (IoU ≥ 0,5).
4. **Etapa 5:** ajuntar detector + classificador + tauler → casella de cada peça → matriu 8×8.
