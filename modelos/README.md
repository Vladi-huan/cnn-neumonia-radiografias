# Pesos entrenados

- `cnn_desde_cero.keras`: modelo final (CNN desde cero, 1.21 M parámetros, 224×224×3, salida sigmoide = probabilidad de neumonía). Umbral clínico: 0.59 (ver `resultados/paso3/resumen_paso3.json`).
- `densenet121_tl.keras`: modelo de comparación (DenseNet121 con transfer learning).

Carga en Python:

```python
import keras
modelo = keras.models.load_model("modelos/cnn_desde_cero.keras")
```

La entrada son imágenes RGB de 224×224 con valores de 0 a 255; el modelo hace la normalización internamente.
