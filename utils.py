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
# Versión ampliada (análisis de errores): "No hay un hábito tabáquico establecido" no se negaba
NEGACION_AMPLIADA = re.compile(r'^(niega|sin|no refiere|no presenta|descarta|no se observan?'
                               r'|no hay( un)?|ausencia de|tampoco|no)\s+')


def marcar_negaciones(texto, patron=NEGACION):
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
        m = patron.match(frase)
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

# Conceptos de riesgo que aparecen en las notas con muchas redacciones distintas
# (sacados de leer los falsos negativos en analisis_errores.ipynb)
CONCEPTOS = {
    'kw_hta': r'\bhta\b|hipertens|mal control|control de su presión arterial es malo',
    'kw_adherencia_mala': r'adherencia irregular|falta de adherencia|interrumpe el tratamiento'
                          r'|dificultades para seguir|no sigue las pautas|no parece comprometido|olvida',
    'kw_tabaco': r'tabaquismo|tabaco|cigarr|fuma',
    'kw_familia': r'progenitor|padre|madre|herman|familiar',
    'kw_metabolico': r'metabólic|síndrome x|diabet|obesi',
    'kw_dieta': r'frit|rebozad|sodio|proinflamatori|ultraprocesad|bajo consumo de frutas',
    'kw_sedentario': r'sentad|sedentari',
    'kw_estres': r'estrés|laboral|desconectar|competitividad',
    'kw_toxicos': r'alcohol|drogas|sustancias',
}
# Medidas que se promedian entre todas las visitas del paciente
COLS_PACIENTE = ['presion_mediana', 'colesterol_total', 'hdl', 'ldl', 'glucosa_ayunas', 'imc']


class LimpiezaCardio(BaseEstimator, TransformerMixin):
    """Limpia errores y crea las variables nuevas.
    Lo único que aprende en fit (con train) es la diferencia típica
    colesterol_total - (HDL + LDL), para corregir los colesteroles erróneos.

    Opciones añadidas tras el análisis de errores (por defecto apagadas = modelo original):
    - negaciones_ampliadas: reconoce más formas de negar ("no hay", "ausencia de"...).
    - palabras_clave: columnas 0/1 con conceptos de riesgo de las notas (CONCEPTOS).
    - por_paciente: medias de las medidas de todas las visitas del paciente, nº de visitas,
      conceptos en cualquier visita y las notas de todas sus visitas juntas ('notas_pac').
      No usa el target: solo junta las X del mismo nhc, igual que ya se hacía con fumador."""

    def __init__(self, umbral_colesterol=40, negaciones_ampliadas=False,
                 palabras_clave=False, por_paciente=False):
        self.umbral_colesterol = umbral_colesterol
        self.negaciones_ampliadas = negaciones_ampliadas
        self.palabras_clave = palabras_clave
        self.por_paciente = por_paciente

    def fit(self, X, y=None):
        diff = X['colesterol_total'] - (X['hdl'] + X['ldl'])
        self.diff_colesterol_ = diff[diff <= self.umbral_colesterol].median()
        return self

    def transform(self, X):
        X = X.copy()

        # Fumador: recuperar el dato de otras visitas del mismo paciente (historial).
        # En el EDA el hábito no cambia entre visitas y todos los recuperados son 1.
        # Los que no tienen el dato en ninguna visita siguen NaN y los imputa el ColumnTransformer.
        X['fumador'] = X['fumador'].fillna(X.groupby('nhc')['fumador'].transform('max'))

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
        patron = NEGACION_AMPLIADA if self.negaciones_ampliadas else NEGACION
        X['notas_proc'] = X['notas_medicas'].apply(marcar_negaciones, patron=patron)

        if self.palabras_clave or self.por_paciente:
            texto = X['notas_medicas'].fillna('').str.lower()
            for nombre, regex in CONCEPTOS.items():
                X[nombre] = texto.str.contains(regex).astype(int)

        if self.por_paciente:
            nhc = X['nhc']
            for col in COLS_PACIENTE:
                X[col + '_pac'] = X[col].groupby(nhc).transform('mean')
            X['n_visitas'] = nhc.map(nhc.value_counts())
            for nombre in CONCEPTOS:
                X[nombre + '_pac'] = X[nombre].groupby(nhc).transform('max')
            X['notas_pac'] = X['notas_proc'].groupby(nhc).transform(lambda s: ' || '.join(s))

        return X.drop(columns=COLS_A_ELIMINAR)


# ---------------------------------------------------------------------------
# ColumnTransformer: imputación, codificación y escalado
# ---------------------------------------------------------------------------
NUMERICAS = ['edad', 'altura_cm', 'peso_kg', 'imc', 'presion_mediana', 'colesterol_total',
             'hdl', 'ldl', 'actividad_h', 'anio']
BINARIAS = ['antecedentes_familiares', 'visita_nocturna']
CATEGORICAS = ['hospital_origen', 'provincia']


def construir_preprocesador(indicador_fumador=True, usar_texto=True, escalar=True,
                            palabras_clave=False, por_paciente=False):
    """palabras_clave / por_paciente deben coincidir con las opciones de LimpiezaCardio."""
    escalador = StandardScaler() if escalar else 'passthrough'
    transformadores = [
        ('num', make_pipeline(SimpleImputer(strategy='median'), escalador), NUMERICAS),
        # Glucosa: faltante estructural -> mediana + indicador
        ('glucosa', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), escalador),
         ['glucosa_ayunas']),
        # Fumador: los desconocidos son fumadores -> imputar 1 (+ indicador opcional)
        ('fumador', SimpleImputer(strategy='constant', fill_value=1), ['fumador']),
                      #            add_indicator=indicador_fumador), ['fumador']),
        ('bin', 'passthrough', BINARIAS),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAS),
    ]
    if usar_texto:
        # Texto: columna como string (no lista) para que TF-IDF reciba un vector 1D
        transformadores.append(
            ('texto', TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True),
             'notas_proc'))
    if palabras_clave or por_paciente:
        transformadores.append(('kw', 'passthrough', list(CONCEPTOS)))
    if por_paciente:
        transformadores += [
            ('paciente', make_pipeline(SimpleImputer(strategy='median'), escalador),
             [c + '_pac' for c in COLS_PACIENTE] + ['n_visitas']),
            ('kw_paciente', 'passthrough', [k + '_pac' for k in CONCEPTOS]),
            ('texto_paciente', TfidfVectorizer(ngram_range=(1, 2), min_df=10, sublinear_tf=True),
             'notas_pac'),
        ]
    return ColumnTransformer(transformadores)