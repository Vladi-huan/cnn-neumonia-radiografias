"""Demo Gradio: neumonía vs. normal en radiografías de tórax (proyecto académico IA II, UPEA)."""
import json, os
import numpy as np
import tensorflow as tf
import keras
import gradio as gr
import matplotlib.cm as cm
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "resultados", "paso3", "resumen_paso3.json"), encoding="utf-8") as f:
    CFG = json.load(f)
MODELO = keras.models.load_model(os.path.join(BASE, CFG["modelo_final"]["archivo"]))
UMBRAL = CFG["modelo_final"]["umbral"]; IMG = CFG["img"]
CAPA = "b4_relu2" if CFG["modelo_final"]["clave"] == "cero" else "densenet121"

def gradcam(img):
    x = tf.convert_to_tensor(img[None])
    with tf.GradientTape() as tape:
        mapas = None
        for layer in MODELO.layers[1:]:
            if layer.name == "aumento_datos":
                continue
            x = layer(x, training=False)
            if layer.name == CAPA:
                mapas = x; tape.watch(mapas)
        salida = tf.cast(x[:, 0], tf.float32)
    g = tf.cast(tape.gradient(salida, mapas), tf.float32); mapas = tf.cast(mapas, tf.float32)
    cam = tf.nn.relu(tf.reduce_sum(mapas * tf.reduce_mean(g, axis=(1, 2))[:, None, None, :], axis=-1))[0]
    cam = tf.image.resize((cam / (tf.reduce_max(cam) + 1e-8))[..., None], (IMG, IMG))[..., 0].numpy()
    return cam, float(salida[0])

def analizar(imagen):
    if imagen is None:
        return None, None, ""
    img = np.asarray(Image.fromarray(imagen).convert("RGB").resize((IMG, IMG)), dtype="float32")
    cam, p = gradcam(img)
    superpuesta = (0.6 * img + 0.4 * 255 * cm.jet(cam)[..., :3]).clip(0, 255).astype("uint8")
    decision = "NEUMONÍA (revisar con un médico)" if p >= UMBRAL else "NORMAL"
    texto = (f"**Decisión:** {decision}  \nProbabilidad de neumonía: {p:.1%} · umbral clínico {UMBRAL:.2f}  \n"
             "_Herramienta académica entrenada con radiografías pediátricas. No reemplaza el diagnóstico médico._")
    return {"NEUMONÍA": p, "NORMAL": 1 - p}, superpuesta, texto

demo = gr.Interface(
    fn=analizar, inputs=gr.Image(label="Radiografía de tórax (frontal)"),
    outputs=[gr.Label(label="Probabilidades"), gr.Image(label="Grad-CAM: zonas que influyen en la decisión"), gr.Markdown()],
    title="Detección de neumonía en radiografías de tórax con CNN",
    description=f"Modelo: {CFG['modelo_final']['nombre']}. Proyecto de Inteligencia Artificial II, UPEA.",
    flagging_mode="never")

if __name__ == "__main__":
    demo.launch()
