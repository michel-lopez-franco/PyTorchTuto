# Guía de PyTorch y Redes Neuronales

Esta guía práctica te lleva de cero a construir y entrenar modelos con PyTorch usando cuadernos Jupyter (`.ipynb`). Muchos ejemplos funcionan offline con datos sintéticos; los de datasets reales usan `torchvision`.

## Requisitos
- Python 3.8+
- Jupyter (Notebook o JupyterLab)
- PyTorch (CPU o CUDA)

Instalación sugerida (CPU):

```
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch jupyter matplotlib
# Para datasets reales:
pip install torchvision  # opcional
# Para métricas/plots avanzados (opcional):
pip install torchmetrics pandas
```

Abre los cuadernos:

```
jupyter notebook
# o
jupyter lab
```

## Orden recomendado
1. `notebooks/00_Introduccion_PyTorch.ipynb`
2. `notebooks/01_Tensores_Autograd.ipynb`
3. `notebooks/02_Datasets_DataLoaders.ipynb`
4. `notebooks/03_Regresion_Lineal.ipynb`
5. `notebooks/04_MLP_Clasificacion.ipynb`
6. `notebooks/05_CNN_Basico.ipynb`
7. `notebooks/06_Guardar_Cargar_Modelos.ipynb`
8. `notebooks/07_Entrenamiento_GPU_Tips.ipynb`
9. `notebooks/08_Atencion_Basica.ipynb`
10. `notebooks/real/10_MNIST_CNN.ipynb`
11. `notebooks/real/11_CIFAR10_CNN.ipynb`
12. `notebooks/real/12_Validacion_EarlyStopping_Schedulers.ipynb`
13. `notebooks/real/13_StepLR_Ejemplo.ipynb`
14. `notebooks/real/14_CosineAnnealingLR_Ejemplo.ipynb`
15. `notebooks/real/15_CIFAR10_WeightDecay.ipynb`
16. `notebooks/real/16_CIFAR10_Dropout_DataAug.ipynb`
17. `notebooks/real/17_CIFAR10_Comparativa_Regularizacion.ipynb`
20. `notebooks/real/20_LSTM_Secuencia_Seno.ipynb`
21. `notebooks/real/21_LSTM_Texto_CharLevel.ipynb`
22. `notebooks/real/22_Embeddings_LSTM_Clasificacion_Texto.ipynb`
23. `notebooks/real/23_GRU_Secuencia_Seno.ipynb`
24. `notebooks/real/24_LSTM_vs_GRU_Comparativa_Seno.ipynb`
25. `notebooks/real/25_LSTM_vs_GRU_CharLevel_Texto.ipynb`
26. `notebooks/real/26_Transformer_Secuencia_Seno.ipynb`
27. `notebooks/real/27_Transformer_Texto_CharLevel.ipynb`
28. `notebooks/real/28_Transformer_vs_RNN_Seno_Comparativa.ipynb`
29. `notebooks/real/29_Transformer_vs_RNN_Seno_StepLR_WD.ipynb`
30. `notebooks/real/30_Transformer_vs_RNN_Seno_CosineLR_WD.ipynb`
31. `notebooks/real/31_Schedulers_Comparativa_Todos_Modelos.ipynb`

## Contenido por cuaderno
- 00 Introducción: ¿Qué es PyTorch?, tensores vs NumPy, dispositivo (`cpu/cuda`).
- 01 Tensores y Autograd: operaciones básicas, gradientes y grafo dinámico.
- 02 Datos: `Dataset`, `DataLoader`, batching y shuffling.
- 03 Regresión lineal: modelo, pérdida MSE, optimizador SGD.
- 04 MLP Clasificación: red totalmente conectada para un dataset sintético 2D.
- 05 CNN Básico: convoluciones, `Conv2d`, `MaxPool2d`, forward de ejemplo.
- 06 Guardar/Cargar: `state_dict`, `torch.save`, `torch.load`.
- 07 GPU y Tips: mover tensores/modelos a GPU, buenas prácticas.
- 08 Atención Básica: self-attention desde cero en PyTorch.

### Datasets reales (torchvision)
- 10 MNIST CNN: clasificación de dígitos con `Conv2d`, normalización y accuracy.
- 11 CIFAR-10 CNN: data augmentation básico y CNN ligera para 10 clases.
- 12 Validación + Early Stopping + LR Scheduler: ciclo completo con `ReduceLROnPlateau`, paciencia y logging a CSV.
- 13 StepLR: programación por pasos con `step_size` y `gamma` (decrementos escalonados de LR).
- 14 CosineAnnealingLR: programación coseno con `T_max` y `eta_min` (decaimiento suave del LR).
- 15 Weight Decay (L2) en CIFAR-10: uso de `weight_decay` en Adam/SGD y comparación rápida.
- 16 Dropout en CIFAR-10: integración de `nn.Dropout` y augmentations para mejorar generalización.
- 17 Comparativa de regularización: baseline vs Weight Decay vs Dropout vs WD+Dropout con curvas de val_loss/val_acc.

### RNNs (secuencias y texto)
- 20 LSTM Secuencia Seno: predicción del siguiente valor en una serie seno sintética (regresión). 
- 21 LSTM Char-Level: modelo a nivel de carácter con muestreo por temperatura (texto sintético offline).
- 22 Embeddings + LSTM Clasificación: clasificación binaria de frases simples con vocab propio y `nn.Embedding`.
- 23 GRU Secuencia Seno: versión GRU del problema de predicción de siguiente valor.
- 24 LSTM vs GRU (Seno): comparación directa de curvas de validación (MSE).
- 25 LSTM vs GRU (Char-Level): comparación en texto a nivel de carácter con curvas de val loss y muestreo opcional.

### Transformers
- 26 Transformer Secuencia Seno: `TransformerEncoder` con codificación posicional para predicción del siguiente valor y extrapolación.
- 27 Transformer Char-Level: modelo autoregresivo con máscara causal y muestreo por temperatura.
- 28 Transformer vs RNN (Seno): comparación de MSE y eficiencia (parámetros y tiempo/época) entre LSTM/GRU/Transformer.
- 29 WD + StepLR (Seno): aplica weight decay y StepLR a los tres modelos y compara convergencia (MSE).
- 30 WD + CosineAnnealingLR (Seno): aplica CosineAnnealingLR a LSTM/GRU/TF y compara la convergencia (MSE) con el mismo setup.
- 31 StepLR vs Cosine (Seno): en un cuaderno, compara ambos schedulers para LSTM/GRU/TF con subplots por modelo.

## Siguientes pasos
- Sustituir datos sintéticos por datasets reales (MNIST, CIFAR) cuando tengas `torchvision` disponible.
- Añadir validación, early stopping y registro de métricas.
- Experimentar con LR schedulers y regularización.

## Cómo usar validación, early stopping y schedulers
- Abre `notebooks/real/12_Validacion_EarlyStopping_Schedulers.ipynb` y ejecuta las celdas en orden.
- Ajusta `patience` (p.ej., 3–5) para controlar el early stopping y el criterio (`val_loss`).
- Cambia el scheduler según el caso: `ReduceLROnPlateau` (monitoriza `val_loss`) o `StepLR`/`CosineAnnealingLR` (por época).
- Consulta `metrics.csv` para el historial de `train_loss`, `val_loss`, `val_acc` y `lr`; el cuaderno genera gráficas si hay `matplotlib`.
- El mejor modelo se guarda en `best_model.pt`. Para reanudar, carga el checkpoint y redefine optimizador/scheduler si lo deseas.

## Ejercicios con soluciones
- `notebooks/ejercicios/E01_Regresion_Lineal_Tarea.ipynb` y `..._Solucion.ipynb`
- `notebooks/ejercicios/E02_MLP_Clasificacion_Tarea.ipynb` y `..._Solucion.ipynb`
- `notebooks/ejercicios/E03_CNN_MNIST_Tarea.ipynb` y `..._Solucion.ipynb`

Consejo: intenta resolver primero el cuaderno de Tarea y usa la Solución solo para comparar o desbloquearte.
