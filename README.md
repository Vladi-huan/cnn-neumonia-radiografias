# Detección de neumonía en radiografías de tórax con CNN

Proyecto final de **Inteligencia Artificial II** (Ingeniería de Sistemas, UPEA). Clasificación binaria **neumonía vs. normal** en radiografías de tórax pediátricas. Se compara una **CNN entrenada desde cero** con **DenseNet121 con transfer learning**. La evaluación se centra en la **sensibilidad**, e incluye explicabilidad con **Grad-CAM** y una demo web en **Gradio**.

> ⚠️ Herramienta académica. **No es un dispositivo de diagnóstico médico.**

## Resultados principales (conjunto de prueba: 624 radiografías de 432 pacientes nunca vistos)

| Modelo | Umbral | Sensibilidad [IC 95 %] | Especificidad [IC 95 %] | AUC | Falsos negativos | Falsos positivos |
|---|---|---|---|---|---|---|
| **CNN desde cero (modelo final)** | 0.59 | **99.2 %** [98.2–100] | 86.8 % [82.3–91.0] | 0.989 | 3 / 390 | 31 / 234 |
| DenseNet121 (transfer learning) | 0.29 | 98.5 % [97.1–99.5] | 83.3 % [78.3–88.1] | 0.989 | 6 / 390 | 39 / 234 |

El umbral de cada modelo se fijó en **validación** para que la sensibilidad fuera de al menos 95 %. Los intervalos de confianza se calcularon con bootstrap de 2 000 remuestreos.

**Hallazgo importante:** la resolución original de la imagen, por sí sola, predice la clase con un AUC de 0.958. Esto indica un posible atajo del dataset; se analiza con Grad-CAM y se reporta como limitación (ver el informe).

<p align="center"><img src="resultados/paso3/demo_salida.png" width="520" alt="Salida de la demo: probabilidad, decisión y Grad-CAM"></p>

## Estructura del repositorio (según la guía del curso)

```
├── notebooks/
│   ├── paso1_preparacion_datos.ipynb      # Módulo de Preparación de Datos
│   ├── paso2_entrenamiento_modelos.ipynb  # Módulo de Entrenamiento (GPU)
│   └── paso3_evaluacion_gradcam.ipynb     # Módulo de Evaluación e Inferencia + Grad-CAM
├── predecir.py            # Inferencia por consola sobre radiografías nuevas
├── app_gradio.py          # Demo web (Gradio): probabilidad, decisión y mapa Grad-CAM
├── modelos/
│   ├── cnn_desde_cero.keras   # Pesos del modelo final (24 MB)
│   └── densenet121_tl.keras   # Pesos del modelo de comparación (64 MB)
├── resultados/
│   ├── paso1/   # Figuras del análisis exploratorio y resumen_paso1.json (pesos de clase, conteos)
│   ├── paso2/   # Curvas de aprendizaje, comparación en validación, resumen_paso2.json
│   └── paso3/   # ROC/PR, matrices de confusión, calibración, Grad-CAM, atajos, resumen_paso3.json
├── docs/
│   ├── Informe_final_CNN_Neumonia_UPEA.docx   # Informe técnico completo (incluye ética)
│   └── Defensa_CNN_Neumonia_UPEA.pptx         # Presentación de defensa
└── requirements.txt
```

| Requisito de la guía | Dónde está |
|---|---|
| Preparación de datos sin fuga (descargar, limpiar, transformar y dividir) | `notebooks/paso1_preparacion_datos.ipynb` |
| Entrenamiento (arquitectura, compilación, GPU, guardado de pesos) | `notebooks/paso2_entrenamiento_modelos.ipynb` |
| Evaluación e inferencia con el modelo ya entrenado | `notebooks/paso3_evaluacion_gradcam.ipynb` y `predecir.py` |
| Pesos del modelo entrenado | `modelos/cnn_desde_cero.keras` y `modelos/densenet121_tl.keras` |
| Demo o interfaz básica | `app_gradio.py` |
| Presentación de defensa | `docs/Defensa_CNN_Neumonia_UPEA.pptx` |

## Datos

Se usa el dataset de Kermany, D., Zhang, K. y Goldbaum, M. (2018): *Large Dataset of Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images*, Mendeley Data v3, [doi:10.17632/rscbjbr9sj.3](https://doi.org/10.17632/rscbjbr9sj.3), con licencia CC BY 4.0. De ese dataset solo se usa la carpeta `chest_xray`, que tiene 5 856 radiografías de niños de 1 a 5 años.

Los datos **no se incluyen en el repositorio** por su tamaño (7.9 GB). Para conseguirlos:

1. Descarga el zip desde la página del DOI.
2. Guárdalo en tu Google Drive como `MyDrive/PROYECTO IA-II/rscbjbr9sj-3.zip`.

El cuaderno del paso 1 extrae solo las radiografías de tórax. El zip de Mendeley trae otro zip dentro (`ZhangLabData.zip`), y el cuaderno lo maneja solo.

**Preparación sin fuga de datos:**

- Se eliminaron 26 duplicados exactos, detectados por su huella MD5.
- La validación se separa **por paciente**: el 10 % de los pacientes de entrenamiento, con semilla 42.
- El conjunto de prueba original se dejó intacto.

Así quedan 4 683 radiografías de entrenamiento, 523 de validación y 624 de prueba. El desbalance en entrenamiento es de 2.86 radiografías de neumonía por cada normal, y se compensa con pesos de clase (1.93 para normal y 0.675 para neumonía).

## Cómo reproducirlo (Google Colab)

1. Sube a `MyDrive/PROYECTO IA-II/` el zip del dataset y los tres cuadernos.
2. Abre `paso1_preparacion_datos.ipynb` y elige **Entorno de ejecución → Ejecutar todo**. No necesita GPU y tarda unos 15 a 20 minutos. Genera `datos_preparados.zip` y `resultados/paso1/`.
3. Abre `paso2_entrenamiento_modelos.ipynb` con **GPU T4** y ejecútalo entero. Tarda unos 25 minutos y guarda los modelos en `modelos/`.
4. Abre `paso3_evaluacion_gradcam.ipynb` con GPU y ejecútalo entero. Evalúa en el conjunto de prueba, genera el Grad-CAM, guarda `predecir.py` y `app_gradio.py`, y su última celda lanza la demo.

Cada cuaderno monta Google Drive al inicio. Cuando aparezca el aviso, acepta el permiso.

## Uso local con el modelo ya entrenado

```bash
pip install -r requirements.txt
python predecir.py ruta/a/radiografia.jpeg       # inferencia por consola
python app_gradio.py                             # demo web en http://127.0.0.1:7860
```

Los dos scripts leen la configuración (archivo del modelo, umbral clínico y tamaño de imagen) de `resultados/paso3/resumen_paso3.json`, y el modelo de `modelos/cnn_desde_cero.keras`.

## Metodología resumida

- **Entrada:** imágenes de 224×224. Aumento de datos con rotación 3 %, zoom 10 %, traslación 5 % y contraste 10 %, sin volteo horizontal.
- **CNN desde cero:** 4 bloques de [Conv 3×3 → BatchNorm → ReLU] ×2 + MaxPool (de 32 a 256 filtros), seguidos de GlobalAveragePooling, Dense 128, Dropout 0.5 y salida sigmoide. Tiene 1.21 M de parámetros.
- **DenseNet121 (ImageNet):**
  - Fase 1: base congelada, lr 1e-3.
  - Fase 2: ajuste fino del bloque conv5, con BatchNorm congelado y lr 1e-5.
  - Tiene 7.04 M de parámetros.
- **Entrenamiento:** entropía cruzada binaria con pesos de clase, Adam, EarlyStopping por AUC de validación y ReduceLROnPlateau. Precisión mixta en GPU T4.
- **Evaluación:**
  - Métricas: sensibilidad (la principal), especificidad, precisión, F1, AUC y matriz de confusión, con IC 95 % por bootstrap.
  - Errores por subtipo y calibración (índice de Brier).
  - Grad-CAM y análisis de atajos por resolución de la imagen.

## Limitaciones y ética

- Los datos vienen de un solo hospital de China y solo de pacientes pediátricos. El modelo no debe usarse en adultos ni en otras poblaciones sin validación externa.
- La especificidad baja de 98.5 % en validación a 86.8 % en prueba, lo que indica un cambio de distribución. También hay posibles atajos: la resolución de la imagen y algunos mapas Grad-CAM que se fijan en los bordes.
- El umbral prioriza no perder neumonías, a costa de alrededor de 13 % de falsas alarmas en niños sanos. La decisión final siempre corresponde a un profesional de salud.

El análisis completo, basado en los principios de la OMS (2021) para la IA en salud, está en la sección 6 del informe (`docs/`).

## Referencias principales

- Kermany, D. S., et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122–1131.
- Huang, G., et al. (2017). Densely connected convolutional networks. *CVPR*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
- Zech, J. R., et al. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs. *PLoS Medicine*, 15(11).
- Organización Mundial de la Salud (2021). *Ethics and governance of artificial intelligence for health*.
