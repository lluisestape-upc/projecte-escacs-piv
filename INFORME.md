# Reconeixement de posicions d'escacs a partir d'una foto

**Projecte de PIV · Pablo i Lluís**

---

## 1. Objectiu i sistema proposat

A partir d'una foto d'un tauler d'escacs (feta de biaix, amb peces i amb coses al voltant) volem obtenir una **matriu 8×8**
amb la peça que hi ha a cada casella (tipus i color).

```
foto original ──► DETECTOR (YOLOv8n, 1 classe «peça», foto sencera) ──► caixes + confiança
      │                                                                     │
      └──► TAULER (Canny + Hough + patró d'escacs + ajust fi) ──► 4 cantonades + homografia H
                                                                            │
   punt de suport de cada caixa ──► FILTRE ESPACIAL (dins del tauler?) ─────┤
                                                                            ▼
   retall de la foto ORIGINAL ──► CNN (12 classes) ──► classe + confiança   │
                                                                            ▼
   H · punt de suport ──► (fila, columna) ──► política de conflictes ──► MATRIU 8×8
```

- **Etapa 1 – dades:** partició per grups (14/3/3, llavor 42).
- **Etapa 2 – classificador:** CNN petita entrenada des de zero sobre retalls de 64×64 de les caixes anotades.
- **Etapa 3 – tauler:** troba les 4 cantonades de la zona 8×8 i la redreça a 512×512.
- **Etapa 4 – detector:** troba les peces (sense classe) a la foto sencera.
- **Etapa 5 – integració:** filtre amb el quadrilàter, classificació de les caixes conservades i matriu.

Codi: `utils.py` (dades, retalls, CNN), `tablero.py` (etapa 3), `metricas.py` (P/R/F1 propis),
`casillas.py` i `sistema.py` (etapa 5), `yolo/` (entrenament i predicció del detector). Resultats: `notebooks/01…05`.

## 2. Dades i protocol

**Font:** Roboflow Universe, *new-dataset-lv9sg*, versió 2 (workspace `test-t6dds`),
https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2, llicència **CC BY 4.0**.

- 2.077 imatges, 43.142 caixes anotades, 12 classes (la classe genèrica *Chess-Pieces* no s'usa).
  Codis: tipus R (rei), D (dama), T (torre), A (alfil), C (cavall), P (peó) + color B/N.
- Les imatges venen en **grups** `Gxxx` (una sessió de fotos: mateix tauler, llum i posicions semblants). Separem **per
  grups** i no per imatges, perquè si no el model veuria a test fotos gairebé iguals a les de train.
- Partició 14/3/3 grups amb llavor 42 (`notebooks/01_dades.ipynb`, fitxers `data/splits/manifest.csv` i `annotations.csv`):

| partició | grups | imatges | peces |
|---|---|---|---|
| train | G000 G022 G033 G038 G041 G047 G056 G058 G061 G076 G078 G083 G091 G099 | 1.445 | 29.535 |
| validació | G019 G028 G087 | 316 | 7.330 |
| test | G006 G042 G072 | 316 | 6.277 |

| | AN | RN | CN | PN | DN | TN | AB | RB | CB | PB | DB | TB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 1526 | 1445 | 1220 | 7678 | 727 | 2187 | 1549 | 1445 | 1267 | 7579 | 765 | 2147 |
| val | 390 | 316 | 282 | 1914 | 317 | 494 | 358 | 316 | 375 | 1786 | 259 | 523 |
| test | 338 | 316 | 230 | 1696 | 100 | 515 | 339 | 316 | 333 | 1535 | 100 | 459 |

- Comprovacions (notebook 01): grups disjunts entre particions, les 12 classes a totes tres, cap foto duplicada entre particions (hash petit de cada imatge).
- Classes desequilibrades (molts peons) → fem servir **macro-F1** a més de l'accuracy.
- **Protocol:** totes les decisions (models, resolució, llindars, α, mètode del tauler) es prenen amb **validació**.
  Test s'usa **una sola vegada per etapa**, al final.
- **Peces capturades** (a la taula, fora del tauler): no estan anotades. Si el detector les troba, compten com a FP;
  el filtre espacial de l'etapa 5 les ha de treure.

## 3. Preprocessament i resolució

| etapa | entrada | mida | per què |
|---|---|---|---|
| 2 – CNN | retall de la foto **original** | 64×64 (provat 96×96) | 64 dona millor macro-F1 a validació, la meitat de temps per època i 2,25× menys memòria |
| 3 – tauler | foto reduïda | 640 px d'amplada | per trobar rectes llargues sobra detall; ~30 px per casella; molt més ràpid |
| 3 – vista redreçada | homografia | 512×512 (64 px/casella) | múltiple de 8, prou per veure les peces |
| 4 – detector | foto sencera | `imgsz` 1024 (còpies a 1280 px) | les peces són petites (~2–4 % de l'amplada) i a 640 es perden detalls; 1024 cap a la GPU de 8 GB |

- **Retall letterbox:** caixa +10 % de marge per costat → quadrat del costat més llarg (centrat) → el que surt de la foto
  es pinta de gris 114 → `INTER_AREA` a 64×64 → RGB. No estirem perquè deformaria diferent una torre i un alfil.
- **Coordenades:** les anotacions COCO venen com `[x, y, amplada, alçada]` → les passem a `[x0, y0, x1, y1]`.
  El tauler es busca a la foto reduïda (escala `s = 640 / amplada`) i les cantonades es tornen a píxels originals dividint per `s`.
  Les caixes de YOLO es tornen a píxels de la foto original (desfent l'escalat i el *letterbox* intern de YOLO).
  Els punts de suport passen a la vista redreçada amb coordenades homogènies: `[u v w]ᵀ = H·[x y 1]ᵀ`, i després `(u/w, v/w)`.

## 4. Mètodes

### 4.1 Classificador (etapa 2)

CNN des de zero (99.468 paràmetres): 4 blocs [Conv 3×3 + BatchNorm + ReLU + MaxPool 2] amb 16/32/64/128 filtres →
Global Average Pooling → Dropout 0,3 → Linear 12. Adam (lr 0,001), entropia creuada, lots de 128, 12 èpoques; ens quedem
amb l'època amb millor macro-F1 de validació. Modificació provada: augment de dades (gir horitzontal, brillantor/contrast,
desplaçament petit).

### 4.2 Localització del tauler (etapa 3)

1. Gris → desenfocament gaussià → **Canny** (50, 150).
2. **Hough** estàndard: les 300 rectes (ρ, θ) amb més vots.
3. **Dues famílies** amb k-means (k = 2) sobre (cos 2θ, sin 2θ) — l'angle doble fa que 1° i 179° quedin junts.
4. Treure rectes repetides (separació mínima 8 px).
5. **Candidats:** 2 rectes de cada família (de les 20 més votades) → 4 interseccions → quadrilàter; es descarten els que
   surten de la imatge o són massa petits.
6. **Puntuació:** configuració inicial `area` = el més gran. Variant `checker+ring` = es redreça cada candidat a 32×32 i es
   mira que les caselles alternin clar/fosc, amb contrast i uniformes per dins, i es penalitza si el patró continua en un
   anell d'una casella per fora (vol dir que el quadrilàter està desplaçat).
7. **Ajust fi** (millora final): partint del guanyador, es mou cada costat i la reixa sencera en fraccions de casella
   (de −1,25 a +1,25 en passos de 0,125, dues voltes) i es puntua amb 8 px per casella.
8. **Homografia** de les 4 cantonades a un quadrat de 512×512 (8 graus de llibertat → calen 4 punts).

### 4.3 Detector (etapa 4)

**Ultralytics YOLOv8n** amb pesos `yolov8n.pt` **preentrenats a COCO** (https://github.com/ultralytics/ultralytics,
versió 8.4.238). COCO no té cap classe de peces d'escacs i **no hem fet servir cap pes entrenat amb aquest dataset**.
Ajust fi amb les imatges de train, una sola classe `pieza`, `imgsz` 1024, fins a 60 èpoques (`patience` 15), lot 8, llavor 42,
gir horitzontal sí i vertical no. Entrenat en una RTX 2060 Super (`yolo/entrenar_yolo.py`): 49 èpoques (aturat per *early stopping*), millor època 34, 36 min. Per triar llindars guardem
les deteccions de val i test amb confiança ≥ 0,01 i NMS ∈ {0,4; 0,5; 0,6; 0,7} (`yolo/predecir_yolo.py`).

**Avaluació pròpia** (`metricas.py`): TP si IoU ≥ 0,5; emparellament **u a u** voraç per confiança (una anotació no pot
justificar dues deteccions); **agregació global** (sumem TP/FP/FN de totes les imatges i després calculem P, R, F1).
El mateix protocol a totes les taules de detecció.

### 4.4 Integració (etapa 5)

- **Punt de suport:** centre de la vora de baix de la caixa pujat α·alçada (el centre de la caixa cau a la casella del
  darrere per la perspectiva). α triat a validació (5.2).
- **Filtre espacial:** es conserva la caixa si el punt de suport és dins del quadrilàter (o a menys de `tol_px`).
  Sense tauler, no es filtra i no es fa matriu.
- **Classificació:** la CNN de l'etapa 2 sobre retalls de la foto **original** amb la mateixa funció i paràmetres.
- **Casella:** `H·punt` → `floor(u/64), floor(v/64)`; si surt menys d'¼ de casella, a la de la vora; si no, fora.
- **Conflictes:** si dues peces cauen a la mateixa casella guanya la de més confiança detector × classificador; la
  perdedora va a una casella veïna lliure (dreta, esquerra, baix, dalt) i, si no n'hi ha, es descarta. Les dues confiances
  es guarden per separat.

## 5. Experiments i resultats

### 5.1 Classificació (etapa 2) — `notebooks/02_classificador.ipynb`

| configuració (validació) | accuracy | macro-F1 | millor època | s/època |
|---|---|---|---|---|
| **inicial, 64 px (triada)** | **0,978** | **0,967** | 10 | 48 |
| + augment de dades, 64 px | 0,928 | 0,873 | 6 | 49 |
| inicial, 96 px | 0,962 | 0,939 | 12 | 97 |

- L'augment **empitjora** a validació (amb 12 èpoques i una xarxa tan petita no s'aprofita i les corbes oscil·len més).
  96 px tampoc millora i costa el doble. Triem la configuració inicial a 64 px.
- **Test (una vegada): accuracy 0,965, macro-F1 0,942.**
- Errors a validació: 159 de 7.330; 156 són de **tipus** i només 3 tenen el color malament. Confusions principals:
  CN→TN (29), CB→TB (19), PN→TN (18), CN→AN (11), DB→TB (10). Figures: `02_confusion_base64_val.png`, `02_confusion_final_test.png`.

### 5.2 Localització del tauler (etapa 3) — `notebooks/03_tauler.ipynb`

20 imatges de validació i 20 de test fixades a l'atzar (llavor 42) **abans** de provar res. Valoració **visual** C/P/I
(C: reixa a menys d'¼ de casella; P: desplaçada ¼–1 casella o inclou marc; I: una casella sencera o més, o no és el tauler).

| 20 imatges | C | P | I |
|---|---|---|---|
| validació, inicial (`area`) | 0 | 2 | 18 |
| validació, variant (`checker+ring`) | 11 | 6 | 3 |
| validació, variant + ajust fi (**final**) | 18 | 1 | 1 |
| **test, final** | **19** | **1** | **0** |

No és una "exactitud": és una valoració manual sobre 20 imatges. Figures: `03_val20_area.jpg`, `03_val20_checker_ring.jpg`,
`03_val20_rectificadas_variant.jpg`, `03_val20_rectificadas_ajuste_fino.jpg`, `03_test20_rectificadas_final.jpg`.

- **Histogrames HSV** (`03_histogramas.png`): la fusta és molt saturada i el tauler poc, però la paret i la moqueta també
  són poc saturades i l'histograma no diu on és el tauler → fem servir rectes.
- **Perfils de projecció i DFT** (`03_perfiles_dft.png`): abans de redreçar el perfil del gradient horitzontal és desordenat
  (perspectiva: les línies del fons són més juntes; vores de la taula i la moqueta). Després de redreçar, 9 pics cada 64 px
  i la DFT té el màxim a **8 cicles** per amplada (i harmònic a 16). Les peces afegeixen pics entre línies.

### 5.3 Detector (etapa 4) — `notebooks/04_detector.ipynb`

| | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| validació (conf 0,65, NMS 0,6) | 1,000 | 1,000 | 1,000 | 7.328 | 1 | 2 |
| **test** | **1,000** | **0,999** | **0,999** | 6.272 | 3 | 5 |

El llindar de confiança i la NMS es trien amb el millor F1 de validació (`04_umbrales_val.png`; provades NMS 0,4–0,7 i
confiança 0,05–0,95). Totes les NMS donen F1 ≈ 1; amb 0,4 el F1 baixa una mica (0,999) perquè elimina peces juntes.
El detector és gairebé perfecte en aquest dataset. Galeria d'errors: `04_errores_test.png`. Per comparar, el mAP50
d'Ultralytics a validació és 0,9999 i el mAP50-95 0,959 (`outputs/yolo/pieza_n_1024/results.png`), però els números de
l'informe són els nostres.

### 5.4 Integració (etapa 5) — `notebooks/05_sistema.ipynb`

- **α triat a validació: 0,15.** Només depèn de les caixes anotades i dels taulers: a les 18 imatges de validació amb tauler C
  (445 peces), α = 0,15 és l'únic valor amb 0 punts fora i 0 conflictes (α = 0: 4 fora; α = 0,40: 18 fora i 15 conflictes) (`05_alpha.png`).
- **Tolerància del filtre: 300 px** (provades 0, 25, 50, 100, 200 i 300 px; millor F1 del detector amb filtre a validació).
  Amb 0 px el filtre treia 66 peces bones a validació (R 0,991) sense treure cap FP; com més tolerància, millor.
- Tauler localitzat a les 316 + 316 imatges de validació i test (cap sense tauler).

| mateix detector, mateixos llindars | validació P / R / F1 | **test** P / R / F1 |
|---|---|---|
| 1. detector sense filtre | 1,000 / 1,000 / 1,000 | 1,000 / 0,999 / 0,999 |
| 2. detector amb filtre espacial | 1,000 / 1,000 / 1,000 | 1,000 / 0,999 / 0,999 |
| 4. sistema complet (IoU ≥ 0,5 i tipus i color correctes) | 0,978 / 0,978 / 0,978 | **0,970 / 0,969 / 0,969** |

| 3. CNN sobre deteccions conservades amb parella (IoU ≥ 0,5) | retalls | accuracy | macro-F1 |
|---|---|---|---|
| validació | 7.328 | 0,979 | 0,967 |
| **test** | 6.271 | **0,970** | **0,948** |

- El **filtre espacial no canvia els resultats**: el detector no troba les peces capturades (a train no estan anotades i
  les aprèn com a fons), així que no hi ha FP fora del tauler per treure. A test només treu 1 peça bona.
- La CNN dona el mateix amb caixes del detector que amb caixes anotades (macro-F1 test 0,948 contra 0,942 a l'etapa 2):
  les caixes del detector són tan bones com les anotades.
- El sistema complet perd uns 3 punts respecte del detector: pràcticament tot és error de classificació.

**Reconstrucció:** exemples `05_final_0…4.png` (imatges de test del notebook 03). Amb tauler C (4 exemples) les matrius
són correctes a ull. La imatge del paper corbat (test 3, tauler P) és la que té més conflictes (7): la reixa no encaixa a
la columna de l'esquerra, dues peces cauen a la mateixa casella, la perdedora es mou a la veïna (6) o es descarta (1). Per avaluar les 64 caselles construïm una matriu de referència passant les caixes anotades pel mateix punt de suport i la mateixa homografia: a test, el **99,1 %** de les caselles i el **97,0 %** de les ocupades són correctes, i el 63 % dels taulers surten perfectes (73,7 % en els 19 taulers C). No mesura els errors del tauler, que es valoren a part amb C/P/I.

## 6. Anàlisi d'errors

- **Classificador:** gairebé tots els errors són de tipus, sobretot **cavall → torre** i **peó → torre** (des de dalt i amb
  perspectiva tenen siluetes semblants; el cavall vist d'esquena és una forma arrodonida). El color gairebé no falla.
- **Tauler:** el problema principal era la **línia negra fina del marc**, paral·lela a la reixa i amb molts vots a Hough
  (casos P i I de la variant). L'ajust fi ho corregeix gairebé sempre. Queden: paper **corbat** (la homografia suposa un pla,
  val 4 i test 3) i un tauler desplaçat una columna amb moltes peces altes tapant les línies d'un costat (val 16).
- **Detector:** molt pocs errors (test: 5 FN i 3 FP). Els FN són peces **tapades** per altres a les files del fons; els FP,
  alguna caixa doble en una peça alta. Les peces capturades de la taula **no** es detecten (`04_errores_test.png`).
- **Propagació** (`05_propagacion_errores.png`), de les 6.277 peces anotades de test:

| | validació | test |
|---|---|---|
| no detectada | 2 | 5 (0,1 %) |
| treta pel filtre | 0 | 1 (0,0 %) |
| mal classificada | 157 | 188 (3,0 %) |
| correcta | 7.171 | 6.083 (96,9 %) |
| FP del detector trets pel filtre / que queden | 0 / 1 | 0 / 3 |

  **El 97 % dels errors del sistema són de classificació**, sobretot cavall ↔ torre ↔ peó (`05_confusion_detecciones_test.png`).
- **Matriu:** si el tauler està desplaçat una casella, totes les peces cauen a la casella del costat; peces altes a la vora
  poden caure a la casella del darrere si α no s'ajusta a la seva alçada.

## 7. Conclusions i limitacions

- **Sistema complet a test: P 0,970, R 0,969, F1 0,969** (caixa amb IoU ≥ 0,5 i tipus i color correctes).
- El detector YOLOv8n afinat és gairebé perfecte (F1 0,999); el **classificador** és el coll d'ampolla: una CNN petita
  (100 mil paràmetres) des de zero arriba a macro-F1 0,94–0,95 a test, amb errors de tipus (cavall/torre/peó), no de color.
- El filtre espacial no aporta res amb aquest detector (ja ignora les peces de fora), però tampoc fa mal amb prou tolerància.
- Per al tauler, puntuar els candidats amb el **patró d'escacs + anell** és imprescindible (el més gran gairebé mai és el
  tauler) i l'**ajust fi** en fraccions de casella passa de 11 a 18 C a validació (19 C a test).
- Limitacions comprovades:
  - la homografia suposa el tauler **pla**: amb paper corbat la reixa no encaixa a tot arreu;
  - el punt de suport amb un α fix és una aproximació (depèn de l'alçada de la peça i de l'angle de la càmera);
  - les **oclusions** a les files del fons afecten detector i classificador;
  - només 20 + 20 taulers s'han revisat a mà; la resta de val/test es fa servir sense saber si el tauler és correcte;
  - el localitzador tarda ~4 s per imatge en CPU (prova molts candidats).
- Millores que els resultats justifiquen: millorar el **classificador**, que és d'on ve el 97 % de l'error (per exemple,
  més èpoques a 96 px, que encara millorava a l'última època); un model de tauler que admeti petites corbatures.

## 8. Reproductibilitat i contribucions

- **Partició:** `data/splits/manifest.csv` (imatge → grup → partició), llavor **42** (`utils.SEED`, `seed_everything`).
- **Ordre d'execució:** `notebooks/01_dades` → `02_classificador` → `03_tauler` → (GPU) `yolo/exportar_yolo.py`,
  `yolo/entrenar_yolo.py`, `yolo/predecir_yolo.py` → `04_detector` → `05_sistema`. Els models entrenats es guarden a
  `outputs/models/` i els notebooks els carreguen si ja hi són.

| paràmetre final | valor |
|---|---|
| retall CNN | letterbox, marge 10 %, 64×64, gris 114 |
| CNN | 16/32/64/128, GAP, dropout 0,3, Adam 1e-3, lot 128, 12 èpoques, millor època 10 |
| tauler | 640 px, blur 5, Canny 50/150, Hough 30 vots / 300 rectes, 20 rectes per família, `checker+ring` + ajust fi |
| detector | YOLOv8n COCO, `imgsz` 1024, lot 8, millor època 34, conf 0,65, NMS 0,6 |
| integració | α 0,15, `tol_px` 300, tolerància de casella ¼ |

- **Versions:** Python 3.11.9, PyTorch 2.12.0 (CPU), OpenCV 4.13.0, NumPy 2.4.2, scikit-learn 1.9.0, pandas 2.2.3,
  matplotlib 3.10.9; detector (PC amb GPU): ultralytics 8.4.238, PyTorch 2.5.1+cu121, RTX 2060 Super (vegeu `outputs/yolo/RESUM_ENTRENAMENT.md`).
  Única modificació a `entrenar_yolo.py` per a Windows: el codi dins de `if __name__ == "__main__":` (cap hiperparàmetre canviat).
- **Recursos externs:** dataset de Roboflow (CC BY 4.0, citat a l'apartat 2); Ultralytics YOLOv8 i els pesos `yolov8n.pt`
  (COCO). Cap altre model preentrenat: la CNN s'entrena des de zero.
- **Contribucions:** Pablo — ⟨omplir⟩. Lluís — ⟨omplir⟩.
- **Assistents d'IA:** hem fet servir un assistent d'IA (Claude) com a ajuda per escriure i revisar codi i textos, seguint
  la normativa de l'assignatura. Totes les decisions i resultats els hem revisat i els sabem explicar.
