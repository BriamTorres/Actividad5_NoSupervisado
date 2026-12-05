# Actividad5_NoSupervisado — Grupo 6: Monitor Ejecutivo de Voz del Cliente (VoC)

**Rol del equipo:** Célula de Calidad de Producto, CX & Postventa  
**Base de datos:** `ecommerce_taller` en MongoDB Atlas (`ordenes`, `productos`, `clientes`)  
**Repositorio:** `https://github.com/BriamTorres/Actividad5_NoSupervisado.git`

---

## Objetivo del Proyecto

Transformar cientos de reseñas textuales en `ordenes.resena` en decisiones gerenciales accionables:
1. Construir una **Matriz de Impacto vs. Frecuencia** para priorizar qué fallas requieren intervención inmediata con proveedores o logística.
2. Identificar **qué categorías de producto están perdiendo recompra** por insatisfacción recurrente.
3. Desplegar un **Monitor Ejecutivo de Voz del Cliente (VoC)** en Streamlit conectado al artefacto `.joblib` y a MongoDB Atlas.

---

## Estructura del Repositorio

- `db_pipeline.py` — Conexión a MongoDB Atlas (`certifi`) y pipeline del Aggregation Framework (`$match`, `$lookup`, `$unwind`, `$group`, limpieza de `precio_base`, `ciudad: null`, `tiempo_entrega_dias < 0` y cálculo de recompra posterior). *(Base — Briam Torres)*
- `Grupo6_VoC_No_Supervisado.ipynb` — Cuaderno Jupyter con EDA, auditoría de datos sucios, vectorización TF-IDF, modelado NMF / LDA / MiniBatchKMeans, validación y reglas de negocio. *(Base Briam Torres → Completado por Yerson Bautista)*
- `Grupo6_VoC_No_Supervisado.html` — Exportación HTML ejecutada del cuaderno. *(Yerson Bautista)*
- `modelo_voc_grupo6.joblib` — Artefacto serializado con vectorizador TF-IDF, modelos de tópicos/clústeres, métricas y resúmenes de impacto económico. *(Yerson Bautista)*
- `app_voc.py` — Aplicación Streamlit (DSS: Monitor Ejecutivo de Voz del Cliente). *(Johan Sierra)*
- `GUIA_COLABORACION_PROMPTS.md` — Guía paso a paso de Git + Prompts listos para copiar y pegar en Antigravity para Yerson Bautista y Johan Sierra.
- `requirements.txt` — Dependencias Python del proyecto.

---

## Instalación y Ejecución Rápida

Desde la raíz del repositorio (`Actividad5_NoSupervisado/`):

```powershell
# 1. Crear y activar entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Probar conexión y pipeline de MongoDB Atlas
python db_pipeline.py

# 4. Ejecutar la aplicación Streamlit (una vez completada por Johan Sierra)
streamlit run app_voc.py
```
