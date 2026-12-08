"""Inferencia: clasifica radiografías de tórax como NORMAL o NEUMONÍA con el modelo entrenado.
Uso:  python predecir.py ruta1.jpeg [ruta2.jpeg ...]
Herramienta académica: NO es un diagnóstico médico."""
import json, os, sys
import numpy as np
from PIL import Image
import keras

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "resultados", "paso3", "resumen_paso3.json"), encoding="utf-8") as f:
    CFG = json.load(f)
MODELO = keras.models.load_model(os.path.join(BASE, CFG["modelo_final"]["archivo"]))
UMBRAL = CFG["modelo_final"]["umbral"]
IMG = CFG["img"]

def predecir(ruta):
    img = np.asarray(Image.open(ruta).convert("RGB").resize((IMG, IMG)), dtype="float32")[None]
    p = float(MODELO.predict(img, verbose=0)[0, 0])
    return {"archivo": os.path.basename(ruta), "prob_neumonia": round(p, 4),
            "prediccion": "NEUMONÍA" if p >= UMBRAL else "NORMAL", "umbral": UMBRAL}

if __name__ == "__main__":
    for r in sys.argv[1:]:
        print(predecir(r))
