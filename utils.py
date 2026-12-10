"""
Funciones y transformadores de preprocesamiento para la Práctica 1 (riesgo cardiovascular).
Cada decisión está justificada en el EDA.
"""
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer


# ---------------------------------------------------------------------------
# Actividad física: unificar los 4 formatos en horas
# ---------------------------------------------------------------------------
# Cada palabra se mapea al tramo de horas con un riesgo similar (ver EDA)
MAPA_ACTIVIDAD = {'nada': 0.5, 'poco': 2.5, 'moderado': 5.5, 'mucho': 9.0}


def parse_actividad(valor):
    if pd.isna(valor):
        return np.nan
    valor = str(valor).strip().lower()
    if valor in MAPA_ACTIVIDAD:                    # palabras -> horas equivalentes
        return MAPA_ACTIVIDAD[valor]
    numero = re.search(r'\d+[.,]?\d*', valor)      # "~2.8 horas", "2,8 horas", "2.8h"
    return float(numero.group().replace(',', '.')) if numero else np.nan


# ---------------------------------------------------------------------------
# Notas médicas: marcar los síntomas negados
# ---------------------------------------------------------------------------
NEGACION = re.compile(r'^(niega|sin|no refiere|no presenta|descarta|no se observan?|no)\s+')


def marcar_negaciones(texto):
    """'Niega dolor torácico. Refiere fatiga.' -> 'NEG_dolor NEG_torácico fatiga'
    Así "dolor" afirmado y negado son palabras distintas para el modelo."""
    if pd.isna(texto):
        return ''                                   # faltante aleatorio -> texto vacío
    frases = re.split(r'(?<=\.)\s*', str(texto).lower())
    salida = []
    for frase in frases:
        frase = frase.strip().rstrip('.')
        if not frase:
            continue
        m = NEGACION.match(frase)
        if m:
            resto = frase[m.end():]
            salida.append(' '.join('NEG_' + w for w in resto.split()))
        else:
            salida.append(frase)
    return ' . '.join(salida)


# ---------------------------------------------------------------------------
# Transformador de limpieza y creación de variables
# ---------------------------------------------------------------------------
COLS_PAS = ['presion_sistolica_1', 'presion_sistolica_2', 'presion_sistolica_3']
COLS_A_ELIMINAR = ['id', 'nhc', 'fecha_visita', 'codigo_postal', 'talla_zapato',
                   'actividad_fisica', 'notas_medicas'] + COLS_PAS


class LimpiezaCardio(BaseEstimator, TransformerMixin):
    """Limpia errores y crea las variables nuevas.
    Lo único que aprende en fit (con train) es la diferencia típica
    colesterol_total - (HDL + LDL), para corregir los colesteroles erróneos."""

    def __init__(self, umbral_colesterol=40):
        self.umbral_colesterol = umbral_colesterol

    def fit(self, X, y=None):
        diff = X['colesterol_total'] - (X['hdl'] + X['ldl'])
        self.diff_colesterol_ = diff[diff <= self.umbral_colesterol].median()
        return self

    def transform(self, X):
        X = X.copy()

        # Presión: la mediana de las 3 medidas descarta el error de medición
        X['presion_mediana'] = X[COLS_PAS].median(axis=1)

        # Colesterol: corregir valores imposibles (total >> HDL + LDL)
        diff = X['colesterol_total'] - (X['hdl'] + X['ldl'])
        erroneo = diff > self.umbral_colesterol
        X.loc[erroneo, 'colesterol_total'] = X['hdl'] + X['ldl'] + self.diff_colesterol_

        # Actividad física en horas
        X['actividad_h'] = X['actividad_fisica'].apply(parse_actividad)

        # Provincia (2 primeros dígitos del código postal)
        X['provincia'] = (X['codigo_postal'] // 1000).astype(str)

        # Fecha: año (el riesgo sube en 2024-26) y visita nocturna (urgencias)
        fecha = pd.to_datetime(X['fecha_visita'])
        X['anio'] = fecha.dt.year
        hora = fecha.dt.hour
        X['visita_nocturna'] = ((hora >= 21) | (hora <= 6)).astype(int)

        # Notas con negaciones marcadas
        X['notas_proc'] = X['notas_medicas'].apply(marcar_negaciones)

        return X.drop(columns=COLS_A_ELIMINAR)


# ---------------------------------------------------------------------------
# ColumnTransformer: imputación, codificación y escalado
# ---------------------------------------------------------------------------
NUMERICAS = ['edad', 'altura_cm', 'peso_kg', 'imc', 'presion_mediana', 'colesterol_total',
             'hdl', 'ldl', 'actividad_h', 'anio']
BINARIAS = ['antecedentes_familiares', 'visita_nocturna']
CATEGORICAS = ['hospital_origen', 'provincia']


def construir_preprocesador(indicador_fumador=True, usar_texto=True, escalar=True):
    escalador = StandardScaler() if escalar else 'passthrough'
    transformadores = [
        ('num', make_pipeline(SimpleImputer(strategy='median'), escalador), NUMERICAS),
        # Glucosa: faltante estructural -> mediana + indicador
        ('glucosa', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), escalador),
         ['glucosa_ayunas']),
        # Fumador: los desconocidos son fumadores -> imputar 1 (+ indicador opcional)
        ('fumador', SimpleImputer(strategy='constant', fill_value=1,
                                  add_indicator=indicador_fumador), ['fumador']),
        ('bin', 'passthrough', BINARIAS),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAS),
    ]
    if usar_texto:
        # Texto: columna como string (no lista) para que TF-IDF reciba un vector 1D
        transformadores.append(
            ('texto', TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True),
             'notas_proc'))
    return ColumnTransformer(transformadores)