# Reconeixement de posicions d'escacs a partir d'una foto

*Memòria del projecte de PIV · Pablo i Lluís · Codi: https://github.com/lluisestape-upc/projecte-escacs-piv*

## 1. Objectiu i resultat final

L'objectiu és, a partir d'una foto d'un tauler d'escacs feta de biaix (amb peces, la taula i el fons), obtenir una
**matriu 8×8** amb la peça de cada casella, indicant tipus (rei R, dama D, torre T, alfil A, cavall C, peó P) i color
(blanc B, negre N).

El sistema encadena cinc passos: (1) un **detector** troba les peces a la foto sencera, sense classificar-les; (2) es
**localitza el tauler** i se'n calcula la homografia cap a una vista des de dalt; (3) un **filtre espacial** conserva
només les caixes amb el punt de suport dins del tauler; (4) una **CNN** classifica cada caixa en una de les 12 classes;
(5) el punt de suport de cada peça passa per la homografia i dona la **casella**.

![Exemple de test: a l'esquerra, la imatge d'entrada amb les deteccions i la classe predita; al mig, la vista redreçada amb els punts de suport; a la dreta, la configuració del tauler predita pel sistema. Totes les peces són a la seva casella.](outputs/figures/05_final_3.png){w=16.5}

**Resultat final (test):** el sistema complet reconeix correctament (caixa, tipus i color) el **96,9 %** de les peces
(F1 = 0,969). Sobre les 64 caselles encerta el **99,1 %** de les caselles i el **97,0 %** de les caselles ocupades, i
el **63 %** dels taulers surten perfectes.

## 2. Mètode i decisions de disseny

**Dades i protocol.** Dataset públic de Roboflow Universe (*new-dataset-lv9sg* v2, CC BY 4.0): 2.077 imatges, 43.142
peces, 12 classes. Les fotos venen en grups (sessions amb el mateix tauler i la mateixa llum), així que separem **per
grups** (14/3/3, llavor 42): si barregéssim fotos d'un mateix grup, el test seria optimista. Totes les decisions es prenen
amb **validació** i el test s'avalua **una sola vegada** per etapa.

| partició | grups | imatges | peces |
|---|---|---|---|
| train | 14 | 1.445 | 29.535 |
| validació | 3 | 316 | 7.330 |
| test | 3 | 316 | 6.277 |

**Localització i rectificació del tauler.** Sobre la foto reduïda a 640 px: Canny → transformada de Hough (300 rectes) →
dues famílies de rectes amb k-means sobre l'angle doble → quadrilàters candidats (2 + 2 rectes). La decisió clau és
**com triar el candidat**: el quadrilàter més gran gairebé mai és el tauler (agafa la taula o la moqueta de quadres), així
que redrecem cada candidat i el puntuem segons si **sembla un tauler** (caselles que alternen clar/fosc amb contrast) i
penalitzem que el patró continuï en un anell exterior (vol dir que està desplaçat una casella). Finalment fem un **ajust
fi**: movem els costats en fraccions de casella (passos d'1/8) i ens quedem amb la millor posició. Amb les 4 cantonades
calculem la homografia cap a una vista de 512×512 (64 px per casella).

**Detecció de peces.** YOLOv8n d'Ultralytics preentrenat a COCO (cap classe d'escacs; no hem fet servir pesos
entrenats amb aquest dataset), afinat amb una **sola classe «peça»** a 1024 px (les peces fan un 2–4 % de l'amplada de la
foto). Separar detecció i classificació permet avaluar cada part per separat. La confiança (0,65) i la NMS (0,6) es
trien amb el millor F1 de validació.

**Classificació.** CNN pròpia entrenada des de zero (~100.000 paràmetres): 4 blocs Conv 3×3 + BatchNorm + ReLU + MaxPool
(16/32/64/128 filtres), Global Average Pooling, Dropout 0,3 i capa lineal. Els retalls es fan de la foto **original**, amb
un 10 % de marge i quadrats amb farciment gris (*letterbox*), per no deformar la silueta, que és el que distingeix les
peces. Vam comparar a validació la configuració inicial (64 px) amb augment de dades i amb 96 px; ens quedem amb la
inicial, que és la millor (taula 2).

**Assignació a caselles.** El centre de la caixa no serveix: per la perspectiva, el cap d'una peça alta cau a la casella
del darrere. Fem servir un **punt de suport** a prop de la base (vora inferior pujada α·alçada). α = 0,15 es tria a
validació amb les caixes anotades: és l'únic valor sense peces fora del tauler ni dues peces a la mateixa casella. Si dues
peces cauen a la mateixa casella, guanya la de més confiança detector × classificador i l'altra es mou a una veïna lliure.

## 3. Resultats i avaluació

Les mètriques de detecció les calculem nosaltres: una detecció és correcta si té IoU ≥ 0,5 amb una anotació, amb
emparellament u a u i sumant TP, FP i FN de totes les imatges. Totes les xifres són de **test** (316 imatges), excepte
on s'indica.

**Taula 1. Rendiment per etapa i del sistema complet (test).**

| component | mètrica | resultat |
|---|---|---|
| Detector (classe «peça») | precisió / recall / F1 | 1,000 / 0,999 / **0,999** (3 FP, 5 FN) |
| Detector + filtre espacial | precisió / recall / F1 | 1,000 / 0,999 / 0,999 |
| Classificador sobre caixes anotades | accuracy / macro-F1 | 0,965 / **0,942** |
| Classificador sobre les deteccions | accuracy / macro-F1 | 0,970 / 0,948 |
| Sistema complet (caixa + tipus + color) | precisió / recall / F1 | 0,970 / 0,969 / **0,969** |
| Sistema sobre les 64 caselles | caselles correctes | **99,1 %** (0,6 caselles malament per tauler) |
| | caselles ocupades correctes | 97,0 % |
| | taulers perfectes (64/64) | 63,0 % (73,7 % en els 19 taulers C) |

Per avaluar les 64 caselles construïm una matriu de referència passant les **caixes anotades** pel mateix punt de suport i
la mateixa homografia, i la comparem casella a casella amb la predita. Mesura detector + classificador + assignació; la
qualitat del tauler es valora a part (taula 3).

**Taula 2. Selecció del classificador (validació).**

| configuració | accuracy | macro-F1 |
|---|---|---|
| **inicial, 64 px (triada)** | **0,978** | **0,967** |
| amb augment de dades, 64 px | 0,928 | 0,873 |
| inicial, 96 px | 0,962 | 0,939 |

L'augment de dades empitjora (xarxa petita i només 12 èpoques) i 96 px no millora i tarda el doble per època.

**Taula 3. Localització del tauler (valoració visual de 20 imatges fixades a l'atzar abans de provar res).** C: la reixa
encaixa (error < ¼ de casella); P: parcial; I: incorrecte.

| mètode | C | P | I |
|---|---|---|---|
| validació, el quadrilàter més gran | 0 | 2 | 18 |
| validació, patró d'escacs + anell | 11 | 6 | 3 |
| validació, + ajust fi (final) | 18 | 1 | 1 |
| **test, final** | **19** | **1** | **0** |

El tauler es localitza a les 632 imatges de validació i test.

![Mètode final del tauler a les 20 imatges de validació: vista redreçada amb la reixa 8×8 i una casella de marge.](outputs/figures/03_val20_rectificadas_ajuste_fino.jpg){w=12}

El detector és gairebé perfecte: el dataset és molt homogeni (mateix tipus de tauler i sala, peces grans a 1024 px) i
decidir «hi ha peça o no» és fàcil. No hi ha fuga de dades (partició per grups, sense fotos duplicades) i el mAP50
d'Ultralytics a validació (0,9999) ho confirma. Una conseqüència inesperada: el detector **no troba les peces capturades**
que hi ha a la taula, perquè no estan anotades i les ha après com a fons. Per això el filtre espacial no canvia els
resultats; amb tolerància 0 fins i tot treia 66 peces bones de la vora a validació, i validació tria una tolerància de
300 px.

## 4. Anàlisi d'errors i conclusions

**Origen dels errors.** Seguim cada peça anotada de test al llarg de la cadena:

| on es perd | peces | % |
|---|---|---|
| no detectada | 5 | 0,1 % |
| treta pel filtre espacial | 1 | 0,0 % |
| mal classificada | 188 | 3,0 % |
| correcta | 6.083 | 96,9 % |

Gairebé tot l'error (≈ 97 %) ve del **classificador**, i és de **tipus**, no de color: a validació, 156 dels 159
errors confonen el tipus (cavall → torre, peó → torre, cavall → alfil). La figura següent mostra el cas més dolent
dels 20 taulers revisats: la càmera és gairebé zenital i, vistes des de dalt, les peces negres perden la silueta.
El rei es confon amb una torre i el cavall, el peó i la dama, amb alfils.

![Error representatiu (test 19). Les caixes vermelles són peces mal classificades; al mig, els retalls que veu la CNN (classe real → predita); a la dreta, la matriu amb les 4 caselles errònies.](outputs/figures/memoria_error_test19.png){w=16.5}

Els pocs errors del detector són peces **tapades** per altres a les files del fons. Al tauler, l'error principal era una
línia fina del marc, paral·lela a la quadrícula, que Hough confonia amb la vora; l'ajust fi ho corregeix. El que queda és
el **paper corbat** (test 3): la homografia suposa un pla i la reixa no encaixa a la columna de l'esquerra, cosa que
provoca 7 conflictes de casella.

![Error del tauler (test 3, paper corbat): la reixa no encaixa a l'esquerra i diverses peces cauen a la mateixa casella; la política de conflictes en mou sis a la casella veïna i en descarta una.](outputs/figures/05_final_0.png){w=16.5}

**Limitacions.** (1) La homografia suposa un tauler pla. (2) El punt de suport amb α fix és una aproximació que depèn de
l'alçada de la peça i de l'angle de la càmera. (3) Les oclusions a les files del fons. (4) Només hem revisat a mà 20 + 20
taulers; la valoració C/P/I és visual. (5) El localitzador tarda uns 4 s per imatge en CPU.

**Millores proposades.** Els resultats indiquen que cal millorar el **classificador**, que és d'on ve gairebé tot l'error:
per exemple, entrenar més èpoques a 96 px (encara millorava a l'última), o donar a la CNN més context per a les vistes
zenitals. Per al tauler, un model que admeti petites corbatures (per exemple, ajustar la reixa per trossos).

**Conclusió.** El sistema funciona sobre imatges no vistes: F1 de 0,969 per peça i 99,1 % de caselles correctes. Les
decisions clau han estat separar les dades per grups, puntuar els candidats del tauler segons si semblen un tauler
(amb l'ajust fi), separar detecció i classificació, i fer servir un punt de suport a la base de la peça.

---

*Recursos externs: dataset de Roboflow Universe «new-dataset-lv9sg» v2 (workspace test-t6dds, CC BY 4.0);
Ultralytics YOLOv8 (yolov8n.pt, COCO); PyTorch, OpenCV, NumPy, scikit-learn, pandas, matplotlib. Hem fet servir un
assistent d'IA (Claude) com a ajuda per escriure i revisar codi i textos.*
