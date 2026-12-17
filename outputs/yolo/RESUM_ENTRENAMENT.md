# Resum de l'entrenament del detector (etapa 4), PC amb RTX 2060 Super

Data: 14/12/2026.

## Entorn
- GPU: NVIDIA GeForce RTX 2060 SUPER (8 GB), driver 596.71
- Python 3.11.9
- torch 2.5.1+cu121 (CUDA 12.1, cuDNN 9.1.0), torchvision 0.20.1+cu121
- ultralytics 8.4.238
- Pesos de partida: `yolov8n.pt` (COCO, Ultralytics)

## Configuració final
- `batch=8` (no hi ha hagut cap error de memòria; ús de ~2,5 GB de VRAM)
- `workers=4` (sense canvis)
- La resta, com a l'script: imgsz 1024, epochs 60, patience 15, seed 42, fliplr 0.5, flipud 0.0

## Resultat
- Èpoques fetes: **49** de 60. S'ha aturat per *early stopping*, perquè en 15 èpoques no ha millorat.
- Millor època: **34**. És la que es desa a `weights/best.pt`.
- Temps total d'entrenament: **2133 s (35,6 min)** segons `results.csv`, uns 36 min de rellotge.
- Validació de la millor època (època 34, de `results.csv`, mètriques d'Ultralytics):
  - **mAP50 = 0.99994**
  - **mAP50-95 = 0.95932**
  - P = 0.99933, R = 0.99959
- Recordatori: aquests mAP són els d'Ultralytics, no els de l'informe. Els de l'informe surten del notebook 04.

## Prediccions
- `python yolo/predecir_yolo.py` → `outputs/detecciones_yolo.pkl`: 632 imatges (val + test), amb NMS 0.4, 0.5, 0.6 i 0.7, conf ≥ 0.01. Cada NMS ha trigat uns 15 s.

## Canvis fets als scripts
1. `yolo/entrenar_yolo.py`: tot el codi a partir de `ROOT = ...` s'ha posat dins de `if __name__ == "__main__":`.
   El motiu és que a Windows els workers del DataLoader es creen amb *spawn* i tornen a importar l'script. Sense aquesta guarda,
   l'entrenament es quedava penjat just abans de la primera època. **No s'ha canviat cap hiperparàmetre** (ni `batch`
   ni `workers`).
2. `yolo/predecir_yolo.py`: cap canvi.

## Altres notes
- Al `.venv` hi he hagut d'afegir `pandas`, que `utils.py` necessita i `ultralytics` no instal·la.
- L'entorn virtual és a `C:\Users\luigi\.venvs\escacs_gpu` i no a `.venv` dins de la carpeta, perquè aquesta carpeta és
  dins de OneDrive i no volia que sincronitzés ~5 GB de torch.
- Durant l'entrenament hi havia altres programes fent servir la GPU (un joc obert, ~5 GB de VRAM). No ha causat errors,
  però pot haver fet l'entrenament una mica més lent.
