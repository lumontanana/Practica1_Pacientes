# Predicción de riesgo cardiovascular

Práctica 1 de Aprendizaje Automático: **análisis, procesamiento y predicción supervisada**.

A partir de un conjunto de datos simulado de visitas de pacientes a hospitales, el objetivo es predecir si cada visita presenta **riesgo cardiovascular** (`riesgo_cv`, 0/1). La métrica de evaluación es el **F1-score**, ya que las clases están desbalanceadas.

## Resultados

| Validación | AUC | F1 |
|---|---|---|
| Validación cruzada (StratifiedGroupKFold) | 0.937 | 0.735 (umbral 0.35) |
| Hold-out (20 % de pacientes) | 0.936 | 0.738 |

El modelo final es una **regresión logística** (`C = 1`, sin indicador de fumador, TF-IDF con `min_df = 10`) con umbral de decisión **0.35**.

## Estructura del repositorio

```
├── EDA.ipynb                  # Análisis exploratorio de datos
├── modelado.ipynb             # Comparación de modelos, GridSearchCV y elección del umbral
├── utils.py                   # Funciones y transformadores de preprocesamiento
├── Práctica 1 - ....ipynb     # Enunciado de la práctica
├── cardio_risk_train.csv      # Datos de entrenamiento
├── cardio_risk_test.csv       # Datos de test
├── sample_submission.csv      # Formato de la entrega
└── requirements.txt
```

## Análisis exploratorio (EDA)

Principales hallazgos que justifican el preprocesamiento:

- **Pacientes repetidos**: un mismo paciente (`nhc`) aparece en varias visitas, por lo que la validación se agrupa por paciente para evitar fugas de información.
- **Fumador**: los valores desconocidos son en realidad fumadores (el hábito no cambia entre visitas y su tasa de riesgo coincide con la de los fumadores). Se imputan como `1`.
- **Glucosa en ayunas**: faltante estructural (no se mide en menores de 50 años). Se imputa con la mediana y se añade un indicador.
- **Actividad física**: viene en varios formatos (`~2.8 horas`, `2,8 horas`, `2.8h`, `nada/poco/moderado/mucho`). Se unifica a horas, asignando a cada palabra el tramo de horas con un riesgo similar.
- **Presión sistólica**: hay errores de medición en una de las tres tomas, así que se usa la **mediana** de las tres.
- **Colesterol**: en ~1 % de las visitas `colesterol_total` supera en más de 200 mg/dL a `HDL + LDL`. Son errores de registro y se corrigen.
- **Código postal**: demasiados valores (791); se reduce a la **provincia** (dos primeros dígitos).
- **Fecha de visita**: el riesgo sube en los últimos años (2024-26) y en las visitas **nocturnas** (urgencias).
- **Notas médicas**: se marcan los síntomas **negados** (`Niega dolor torácico` → `NEG_dolor NEG_torácico`) para distinguirlos de los afirmados, y se vectorizan con TF-IDF.
- **Talla de zapato**: no aporta información y se elimina.

## Preprocesamiento

Todo el preprocesamiento está en [`utils.py`](utils.py) y se aplica **dentro de un `Pipeline`** de scikit-learn, de modo que lo que se aprende de los datos (medianas, escalado, vocabulario TF-IDF…) se ajusta solo con el conjunto de entrenamiento de cada fold, **sin data leakage**:

1. `LimpiezaCardio`: transformador propio que limpia errores y crea las variables nuevas.
2. `construir_preprocesador()`: `ColumnTransformer` con imputación, *one-hot encoding*, escalado y TF-IDF.

## Modelado

Se compararon seis modelos con `StratifiedGroupKFold` (agrupando por paciente):

| Modelo | AUC | F1 (umbral 0.5) |
|---|---|---|
| **Regresión logística** | **0.936** | **0.726** |
| HistGradientBoosting | 0.923 | 0.689 |
| Random Forest | 0.902 | 0.528 |
| k-NN | 0.819 | 0.542 |
| Árbol de decisión | 0.700 | 0.531 |
| Naive Bayes | 0.554 | 0.377 |

Después se ajustaron los hiperparámetros con `GridSearchCV` y se eligió el umbral de decisión que maximiza el F1 en validación cruzada, comprobándolo en un hold-out del 20 % de los pacientes.

## Uso

```bash
git clone https://github.com/lumontanana/Practica1_Pacientes.git
cd Practica1_Pacientes
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Ejecuta primero `EDA.ipynb` y después `modelado.ipynb`.

## Tecnologías

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter
