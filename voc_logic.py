"""Contrato del artefacto de Persona 2 y cálculos del DSS de Sebastian Sierra.

No entrena modelos, no escribe en MongoDB y no asume causalidad ni una moneda.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any
import warnings
import joblib
import numpy as np
import pandas as pd

REQUIRED_KEYS = {'tfidf_vectorizer', 'nmf_model', 'lda_model', 'kmeans_model',
                 'modelo_ganador_nombre', 'topicos_labels', 'matriz_impacto_df',
                 'recompra_categoria_df', 'metricas_comparacion', 'fecha_entrenamiento'}
REQUIRED_COLUMNS = {'id_orden', 'id_cliente', 'fecha_orden', 'comentario', 'calificacion',
                    'total_orden', 'tuvo_recompra', 'categoria_principal',
                    'entrega_negativa', 'ciudad_cliente', 'precio_base_promedio'}


def cargar_artefacto(path: str | Path) -> dict:
    """Solo cargar el joblib de confianza entregado en este repositorio."""
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        artifact = joblib.load(path)
    if not isinstance(artifact, dict) or not REQUIRED_KEYS <= artifact.keys():
        raise ValueError('El artefacto no cumple el contrato de Persona 2.')
    if any('InconsistentVersionWarning' == w.category.__name__ for w in captured):
        raise ValueError('Versión incompatible: instala scikit-learn==1.9.1.')
    if artifact['modelo_ganador_nombre'].upper() != 'NMF':
        raise ValueError('Este contrato de inferencia corresponde al NMF entregado por Persona 2.')
    vectorizer, nmf = artifact['tfidf_vectorizer'], artifact['nmf_model']
    if nmf.components_.shape[1] != len(vectorizer.get_feature_names_out()):
        raise ValueError('El vocabulario y las dimensiones del modelo no coinciden.')
    if len(artifact['topicos_labels']) != nmf.components_.shape[0]:
        raise ValueError('Faltan etiquetas para algunos tópicos.')
    if artifact['lda_model'].components_.shape[1] != nmf.components_.shape[1]:
        raise ValueError('El modelo LDA no usa el vocabulario esperado.')
    if artifact['kmeans_model'].n_features_in_ != nmf.components_.shape[0]:
        raise ValueError('MiniBatchKMeans no corresponde a la representación NMF entregada.')
    return artifact


def limpiar_texto(texto: str) -> str:
    """Misma limpieza usada al ajustar el vectorizador en el notebook de Yerson."""
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z\s]', ' ', str(texto).lower())).strip()


def pesos_topicos(artifact: dict, textos: list[str]) -> tuple[np.ndarray, np.ndarray]:
    matriz = artifact['tfidf_vectorizer'].transform([limpiar_texto(t) for t in textos])
    weights = artifact['nmf_model'].transform(matriz)
    usable = (matriz.getnnz(axis=1) > 0) & (weights.sum(axis=1) > 1e-12)
    return weights, np.asarray(usable)


def clasificar_resena(artifact: dict, texto: str) -> dict:
    if not str(texto).strip():
        return {'valida': False, 'motivo': 'Escribe una reseña antes de analizarla.'}
    if len(texto) > 5000:
        return {'valida': False, 'motivo': 'Usa una reseña de hasta 5.000 caracteres.'}
    weights, usable = pesos_topicos(artifact, [texto])
    if not usable[0]:
        return {'valida': False, 'motivo': 'No hay señal suficiente en el vocabulario entrenado. Usa texto en inglés o uno de los ejemplos; esta reseña requiere revisión manual.'}
    relativo = weights[0] / weights[0].sum()
    topico = int(relativo.argmax())
    analyzer = artifact['tfidf_vectorizer'].build_analyzer()
    terms = analyzer(limpiar_texto(texto))
    known = set(artifact['tfidf_vectorizer'].vocabulary_)
    cobertura = sum(t in known for t in terms) / len(terms) if terms else 0.
    return {'valida': True, 'topico_id': topico, 'pesos': relativo,
            'cobertura': cobertura, 'etiqueta': artifact['topicos_labels'][topico]['etiqueta'],
            'keywords': artifact['topicos_labels'][topico]['keywords'],
            'regla': artifact['topicos_labels'][topico]['regla_negocio']}


def preparar_datos(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    if df.empty:
        raise ValueError('El pipeline no devolvió reseñas.')
    if not REQUIRED_COLUMNS <= set(df.columns):
        raise ValueError('El pipeline no devuelve todos los campos necesarios para el DSS.')
    if df['id_orden'].duplicated().any():
        raise ValueError('Hay más de una fila por orden: revisar el pipeline antes de sumar montos.')
    out = df.copy()
    out['fecha_orden'] = pd.to_datetime(out.fecha_orden, errors='coerce', utc=True, format='mixed')
    out['calificacion'] = pd.to_numeric(out.calificacion, errors='coerce')
    out['calificacion'] = out.calificacion.where(out.calificacion.between(1, 5))
    amounts = pd.to_numeric(out.total_orden, errors='coerce')
    out['monto_base'] = amounts.where(np.isfinite(amounts) & amounts.ge(0), np.nan)
    # La suma omite montos inválidos; se conserva su conteo en la auditoría.
    out['monto_suma'] = out.monto_base.fillna(0.)
    out['sin_recompra'] = out.tuvo_recompra.eq(0)
    out['baja'] = out.calificacion.le(2)
    out['categoria_principal'] = out.categoria_principal.fillna('Sin Categoría').astype(str)
    weights, usable = pesos_topicos(artifact, out.comentario.fillna('').astype(str).tolist())
    out['topico_id'] = np.where(usable, weights.argmax(axis=1), -1)
    out['exposicion'] = out.monto_suma.where(out.sin_recompra, 0.)
    return out


def resumir_topicos(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    result = []
    for topic, label in artifact['topicos_labels'].items():
        g = df[df.topico_id.eq(int(topic))]
        result.append({'topico_id': int(topic), 'topico': label['etiqueta'], 'resenas': len(g),
            'calificaciones_bajas_pct': float(g.baja.mean()*100) if len(g) else 0.,
            'ticket_medio': float(g.monto_base.mean()) if g.monto_base.notna().any() else 0.,
            'sin_recompra_pct': float(g.sin_recompra.mean()*100) if len(g) else 0.,
            'ordenes_sin_recompra': int(g.sin_recompra.sum()), 'exposicion': float(g.exposicion.sum())})
    return pd.DataFrame(result).sort_values('exposicion', ascending=False)


def resumir_categorias(df: pd.DataFrame) -> pd.DataFrame:
    result = []
    for category, g in df.groupby('categoria_principal', sort=True):
        low = g[g.baja]
        repeated_customers = low.groupby('id_cliente').size()
        repeated_customers = repeated_customers[repeated_customers.ge(2)].index
        repeated = low.id_cliente.isin(repeated_customers)
        result.append({'categoria': category, 'resenas': len(g),
            'calificacion_media': float(g.calificacion.mean()) if g.calificacion.notna().any() else np.nan,
            'recompra_pct': float(g.tuvo_recompra.eq(1).mean()*100),
            'sin_recompra_pct': float(g.sin_recompra.mean()*100),
            'calificaciones_bajas_pct': float(g.baja.mean()*100),
            'ordenes_insatisfaccion_recurrente': int(repeated.sum()),
            'clientes_insatisfaccion_recurrente': len(repeated_customers),
            'exposicion': float(g.exposicion.sum())})
    columns = ['categoria','resenas','calificacion_media','recompra_pct','sin_recompra_pct',
        'calificaciones_bajas_pct','ordenes_insatisfaccion_recurrente',
        'clientes_insatisfaccion_recurrente','exposicion']
    return pd.DataFrame(result, columns=columns).sort_values('exposicion', ascending=False)


def tablas_guardadas(artifact: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    topics = artifact['matriz_impacto_df'].rename(columns={'topico_etiqueta': 'topico',
        'frecuencia_reclamos': 'resenas', 'pct_calificaciones_bajas': 'calificaciones_bajas_pct',
        'ticket_promedio_riesgo': 'ticket_medio', 'tasa_no_recompra': 'sin_recompra_pct',
        'impacto_economico_estimado': 'exposicion'}).copy()
    categories = artifact['recompra_categoria_df'].rename(columns={'categoria_principal':'categoria',
        'total_ordenes':'resenas','calificacion_promedio':'calificacion_media',
        'tasa_recompra_pct':'recompra_pct','ingresos_en_riesgo':'exposicion'}).copy()
    categories['sin_recompra_pct'] = categories.tasa_no_recompra * 100
    categories['calificaciones_bajas_pct'] = categories.pct_insatisfaccion_baja * 100
    categories['ordenes_insatisfaccion_recurrente'] = np.nan
    categories['clientes_insatisfaccion_recurrente'] = np.nan
    return topics, categories


def auditar(df: pd.DataFrame) -> dict[str, Any]:
    return {'resenas': len(df), 'ordenes_unicas': int(df.id_orden.nunique()),
        'entregas_negativas': int(pd.to_numeric(df.entrega_negativa, errors='coerce').fillna(0).sum()),
        'sin_ciudad': int(df.ciudad_cliente.eq('Sin Ciudad').sum()),
        'precios_no_disponibles': int(pd.to_numeric(df.precio_base_promedio, errors='coerce').isna().sum()),
        'montos_no_validos': int(df.monto_base.isna().sum()),
        'montos_cero_pipeline': int(df.monto_base.eq(0).sum()),
        'calificaciones_no_validas': int(df.calificacion.isna().sum()),
        'sin_senal_textual': int(df.topico_id.eq(-1).sum()),
        'fecha_min': df.fecha_orden.min(), 'fecha_max': df.fecha_orden.max()}


def priorizar(tabla: pd.DataFrame, frecuencia: int, impacto: float) -> pd.DataFrame:
    if frecuencia < 0 or not np.isfinite(impacto) or impacto < 0:
        raise ValueError('Los umbrales deben ser finitos y no negativos.')
    out = tabla.copy()
    high_f, high_i = out.resenas.ge(frecuencia), out.exposicion.ge(impacto)
    out['prioridad'] = np.select([out.resenas.eq(0), high_f & high_i, high_f | high_i],
        ['Sin observaciones', 'Intervención inmediata', 'Monitoreo activo'], default='Baja prioridad')
    return out


def simular(exposicion: float, reduccion: float, recuperacion: float, margen: float, costo: float) -> dict:
    valores = np.asarray([exposicion, reduccion, recuperacion, margen, costo], dtype=float)
    if not np.isfinite(valores).all() or exposicion < 0 or costo < 0 or not all(0 <= p <= 1 for p in [reduccion, recuperacion, margen]):
        raise ValueError('Usa montos finitos no negativos y tasas entre cero y uno.')
    ingresos = exposicion * reduccion * recuperacion
    contribucion = ingresos * margen
    neto = contribucion - costo
    return {'ingresos_potenciales': ingresos, 'contribucion': contribucion, 'resultado_neto': neto,
            'roi_pct': neto / costo * 100 if costo > 0 else None,
            'costo_equilibrio': contribucion}


def csv_ejecutivo(tabla: pd.DataFrame) -> bytes:
    # Solo tablas agregadas: nunca IDs, comentarios, nombres ni datos de clientes.
    out = tabla.copy()
    for c in out.select_dtypes(include=['object','string']).columns:
        out[c] = out[c].map(lambda v: "'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v)
    return out.to_csv(index=False).encode('utf-8-sig')
