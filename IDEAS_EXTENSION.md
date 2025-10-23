# Ideas para Extender la Guía de PyTorch y Redes Neuronales

Este documento reúne propuestas para ampliar la guía actual. Están organizadas por áreas, con sugerencias de notebooks, objetivos de aprendizaje y notas de dependencia (todas opcionales). Los títulos de notebooks son orientativos para mantener la consistencia con el repositorio.

## Currículo Avanzado de Entrenamiento
- 40_Optimización_Avanzada.ipynb: AdamW, RMSprop, Lookahead, Lamb; warmup + schedulers combinados.
- 41_Normalización_y_Estabilización.ipynb: BatchNorm, LayerNorm, GroupNorm, Weight Standardization.
- 42_Regularización_Avanzada.ipynb: Label smoothing, Mixup/CutMix (visión), Stochastic Depth.
- 43_Automatización_Experimentos.ipynb: patrones con bucles modulares (train/val/test), callbacks simples.
- 44_Reproducibilidad_y_Seeds.ipynb: seeds, determinismo, control de cudnn.benchmark, hashing de config.

## Métricas, Logging y Gestión de Experimentos
- 50_TensorBoard_Basico.ipynb: scalars, histograms, images, embeddings; estructura de runs.
- 51_TorchMetrics_Practico.ipynb: exactitud, precisión/recobrado/F1, métricas por clase, AUC (binario y multiclase).
- 52_Registro_a_CSV_y_Pandas.ipynb: logging limpio a CSV, carga con pandas, gráficos comparativos.
- 53_Análisis_de_Errores.ipynb: matrices de confusión, curvas PR/ROC, hallazgo de ejemplos difíciles.

## Rendimiento y Escalado
- 60_Profile_y_Bottlenecks.ipynb: torch.profiler, análisis de CPU/GPU, pasos para acelerar.
- 61_Mixed_Precision_Avanzado.ipynb: AMP con autocast/GradScaler, pérdidas de estabilidad y soluciones.
- 62_DDP_MultiGPU_Basico.ipynb: patrón DistributedDataParallel en 1–2 nodos (simulación si no hay GPU múltiple).
- 63_Quantization_Pruning.ipynb: cuantización estática/dinámica y pruning estructural (visión general).

## Visión por Computadora
- 70_Transfer_Learning_ResNet.ipynb: fine‑tuning parcial/total, congelar capas, discriminative LR.
- 71_Augmentaciones_Avanzadas.ipynb: RandAugment/AutoAugment equivalentes simples; mixup/cutmix manuales.
- 72_Interpretabilidad_GradCAM.ipynb: mapas de activación en CNN; casos de sobreajuste vs generalización.
- 73_Detección/Segmentación_Intro.ipynb: overview con pequeñas redes “toy” (sin dependencias externas).

## Procesamiento de Lenguaje Natural
- 80_Tokenización_Subpalabra.ipynb: BPE/Unigram (implementación mínima), comparación vs char‑level.
- 81_Transformer_Encoder_Datos_Tabulados.ipynb: encoder para features categóricas/numéricas (tabular NLP‑like).
- 82_Fine_Tuning_Embeddings.ipynb: inicialización con embeddings preentrenados (si están disponibles) vs aleatorios.

## Generativos
- 90_Autoencoder_y_VAE.ipynb: AE para compresión, VAE para generación; métricas de reconstrucción.
- 91_GAN_Minimal.ipynb: GAN simple en 2D o dígitos sintéticos; trucos de estabilización.
- 92_Diffusion_Mini.ipynb: ruido progresivo y denoising step por step (versión educativa).

## MLOps, Despliegue e Inferencia
- 100_Serialización_Avanzada.ipynb: TorchScript, tracing vs scripting, guardado de pipelines.
- 101_ONNX_Export_Basico.ipynb: exportación a ONNX y consideraciones de compatibilidad.
- 102_Servicio_FastAPI_Demo.md: guía corta para servir un modelo con FastAPI/Uvicorn (CPU) y requests de ejemplo.
- 103_TorchServe_Intro.md: empaquetado de modelo y handler, inferencia batch.

## Interpretabilidad y Debugging
- 110_Captum_Basico.ipynb: saliency, integrated gradients, DeepLIFT (si disponible), ejemplos en MLP/CNN.
- 111_Debugging_Entrenamiento.ipynb: exploding/vanishing gradients, chequeos de inicialización y grad‑checks.

## Datos y Pipelines
- 120_TorchData_WebDataset_Intro.ipynb: patrón de streams (si la dependencia está disponible), shard/batch.
- 121_PyTorch_IterableDataset.ipynb: datasets grandes en streaming, reinicios y estado.
- 122_Preprocesamiento_Tabulado.ipynb: embeddings para categorías, normalización, balanced batching.

## Proyectos Guiados (end‑to‑end)
- 130_Proyecto_CNN_MNIST_Pro.ipynb: pipeline completo con validación cruzada, early stopping, mejores pesos.
- 131_Proyecto_CIFAR10_Pro.ipynb: transfer learning + schedulers + regularización + análisis de errores.
- 132_Proyecto_Texto_Sentiment.ipynb: embeddings + LSTM/GRU/Transformer, balance de clases y métricas.

## Ejercicios y Evaluaciones
- 140_Ejercicios_Avanzados_Vision.ipynb: data augmentation, regularización, tuning de LR.
- 141_Ejercicios_Avanzados_NLP.ipynb: tokenización, máscaras, generación con temperatura/top‑k.
- 142_Rúbrica_Evaluación.md: criterios para evaluar notebooks (claridad, corrección, eficiencia, reproducibilidad).

## Organización y Estándares
- Convenciones de nombres: mantener prefijos y numeración para facilitar el orden (00–39 básicos, 40–69 entrenamiento, 70–99 visión/NLP/generativos, 100+ despliegue/MLops, 130+ proyectos, 140+ ejercicios).
- Dependencias opcionales: marcar en la primera celda del notebook los paquetes adicionales (torchvision, torchmetrics, pandas, captum, onnx, fastapi, uvicorn, webdataset, torchdata) y proveer fallback cuando sea razonable.
- Requisitos offline: preferir datos sintéticos por defecto y añadir rutas a datasets descargables sólo cuando el entorno lo permita.

## Ideas de Integración y Calidad
- Plantilla de loop de entrenamiento: crear un util compartido para evitar repetición (set_seed, train_epoch, validate, save_best).
- Módulos utilitarios: métricas, visualización y logging compatibles entre notebooks.
- Notebooks “compare”: patrones comunes para superponer curvas y tabular resultados (ya iniciado en 28–31).

---

Sugerencias de priorización:
1) Transfer Learning (70) y TensorBoard (50) para impacto rápido.
2) AE/VAE (90) para cubrir generativos educativos.
3) Despliegue (100–103) para cerrar el ciclo entrenamiento→inferencia.
4) Captum (110) e Interpretabilidad para robustecer resultados.

Si quieres, puedo comenzar por dos o tres líneas de trabajo y generar los cuadernos base con plantillas y TODOs para completar en clase.
