# Guía de Trabajo Colaborativo (3 Personas) — Grupo 6 (VoC)

Repositorio independiente: `https://github.com/BriamTorres/Actividad5_NoSupervisado.git`

Esta guía organiza el desarrollo del proyecto **Grupo 6: Priorización de Mejoras de Producto y Servicio Postventa (Voz del Cliente)** en 3 turnos secuenciales sobre Git para evitar conflictos de fusión (*merge conflicts*) y asegurar que el cuaderno, el modelo `.joblib`, el `.html` y la app Streamlit queden 100% integrados.

---

## Resumen de Roles y Flujo Git

| Turno | Integrante | Qué hace | Archivos que entrega | Acción Git |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Briam Torres (Líder Base)** | Crea este repositorio independiente, `db_pipeline.py` (Aggregation Framework probado en Atlas), `requirements.txt`, `README.md`, `Grupo6_VoC_No_Supervisado.ipynb` (Fase 1) y esta guía. | Base inicial en `main` | `git push -u origin main` |
| **2** | **Yerson Bautista (NLP & ML)** | Clona `Actividad5_NoSupervisado`, pega el **Prompt de Yerson Bautista** en Antigravity para completar el modelado NLP (`TF-IDF` + `NMF` + `LDA` + `MiniBatchKMeans`), validación, Matriz Impacto vs. Frecuencia, `.joblib` y `.html`. | `Grupo6_VoC_No_Supervisado.ipynb` (ejecutado), `Grupo6_VoC_No_Supervisado.html`, `modelo_voc_grupo6.joblib` | `git add` → `commit` → `git push origin main` |
| **3** | **Johan Sierra (DSS Streamlit)** | Hace `git pull` (o clona luego de Yerson Bautista), pega el **Prompt de Johan Sierra** en Antigravity para construir el Monitor Ejecutivo VoC (`app_voc.py`) conectado a `modelo_voc_grupo6.joblib` y MongoDB Atlas, con simulador de impacto y reglas de negocio. | `app_voc.py`, actualización final de `README.md` | `git add` → `commit` → `git push origin main` |

---

## Paso 1 — Briam Torres (Base ya inicializada)

La carpeta ya está configurada como repositorio independiente apuntando a `https://github.com/BriamTorres/Actividad5_NoSupervisado.git` en la rama `main`.  
Una vez hecho el `push` inicial, avisa a **Yerson Bautista** que ya puede clonar el repositorio.

---

## Paso 2 — Yerson Bautista: Clonar, Modelar NLP y Exportar `.joblib` + `.html`

### 2.1 Comandos Git iniciales (Yerson Bautista)

```powershell
git clone https://github.com/BriamTorres/Actividad5_NoSupervisado.git
cd Actividad5_NoSupervisado
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2.2 Prompt para copiar y pegar en Antigravity (Yerson Bautista)

Abre la carpeta `Actividad5_NoSupervisado` en Antigravity, copia todo el bloque siguiente y pégalo tal cual:

```text
Estoy trabajando como Yerson Bautista (integrante 2) en el proyecto del Grupo 6 ("Priorización de Mejoras de Producto y Servicio Postventa - Voz del Cliente") en este repositorio `Actividad5_NoSupervisado`.

Ya existe la base en la raíz del proyecto:
- `db_pipeline.py` (conexión a MongoDB Atlas `ecommerce_taller` y pipeline de agregación probado que extrae 1,353 reseñas con cruce a `productos` y `clientes`, limpieza de `precio_base`, `ciudad: null` -> `'Sin Ciudad'`, `entrega_negativa` y `tuvo_recompra`).
- `Grupo6_VoC_No_Supervisado.ipynb` (con la Fase 1 ya creada).
- `6_Proyectos_Decision_No_Supervisado_MongoDB (1).pdf` (en la página 4 están los requisitos y la rúbrica del Grupo 6).

Tu tarea es completar `Grupo6_VoC_No_Supervisado.ipynb`, ejecutarlo de principio a fin sin errores y generar los artefactos para que Johan Sierra construya la app Streamlit:

1. **Fase 2 — Preprocesamiento NLP (TF-IDF)**:
   - Limpia `comentario` (minúsculas, signos, stopwords en inglés ya que las reseñas de la BD están en inglés; justifica técnicamente `ngram_range`, `min_df`, `max_df`, `sublinear_tf=True` y manejo de sesgo).
   - Evalúa también variables de contexto de la orden (`calificacion`, `total_orden` con `log1p`, `tiempo_entrega_dias_limpio`, `tuvo_recompra`, `categoria_principal`).

2. **Fase 3 — Modelado No Supervisado y Comparación Rigurosa**:
   - Entrena y compara **NMF (Non-Negative Matrix Factorization)** y **LDA (Latent Dirichlet Allocation)** sobre la matriz TF-IDF para extraer tópicos latentes (ej. k entre 4 y 8, seleccionando el k óptimo con justificación).
   - Entrena además **MiniBatchKMeans** sobre la representación TF-IDF / tópicos para agrupamiento semántico.
   - Reporta métricas internas y de estabilidad: error de reconstrucción (Frobenius) para NMF, perplejidad / log-likelihood para LDA, y Coeficiente de Silueta + Índice Davies-Bouldin + estabilidad ante distintas semillas (`random_state`) para MiniBatchKMeans.
   - Selecciona el modelo ganador para clasificar nuevas reseñas por tópico crítico y etiqueta cada tópico de forma interpretable con sus palabras clave top.

3. **Fase 4 — Reglas de Negocio, Matriz Impacto vs. Frecuencia y Exportación**:
   - Construye la **Matriz de Impacto vs. Frecuencia** por tópico (frecuencia de reclamo, % de calificaciones bajas 1–2, ticket promedio en riesgo y tasa de no-recompra).
   - Identifica **qué categorías de producto (`Hogar`, `Electrónica`, `Ropa`, `Deportes`) están perdiendo recompra** por insatisfacción recurrente.
   - Cuantifica el impacto económico estimado (ingresos en riesgo por pérdida de recompra) y documenta las limitaciones/riesgos de las políticas sugeridas.
   - Serializa en `modelo_voc_grupo6.joblib` un diccionario completo con: `tfidf_vectorizer`, `nmf_model`, `lda_model`, `kmeans_model`, `modelo_ganador_nombre`, `topicos_labels` (palabras clave + etiqueta de negocio), `matriz_impacto_df`, `recompra_categoria_df`, `metricas_comparacion`, y `fecha_entrenamiento`.
   - Ejecuta el notebook completo y expórtalo a `Grupo6_VoC_No_Supervisado.html` (usando `jupyter nbconvert --to html --execute`).

Verifica que `modelo_voc_grupo6.joblib` y `Grupo6_VoC_No_Supervisado.html` queden creados y funcionales.
```

### 2.3 Comandos Git al finalizar (Yerson Bautista)

```powershell
git status
git add Grupo6_VoC_No_Supervisado.ipynb Grupo6_VoC_No_Supervisado.html modelo_voc_grupo6.joblib
git commit -m "feat: modelado NLP (TF-IDF, NMF, LDA, MiniBatchKMeans), joblib y reporte HTML"
git push origin main
```

Cuando termine el `push`, avisa a **Johan Sierra**.

---

## Paso 3 — Johan Sierra: Pull, Construcción del DSS en Streamlit y Entrega Final

### 3.1 Comandos Git iniciales (Johan Sierra)

Si aún no has clonado el repo:
```powershell
git clone https://github.com/BriamTorres/Actividad5_NoSupervisado.git
cd Actividad5_NoSupervisado
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si ya lo tenías clonado desde el Paso 1, actualiza con `pull`:
```powershell
git pull origin main
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verifica que ya existan `modelo_voc_grupo6.joblib` y `Grupo6_VoC_No_Supervisado.html` en la raíz de la carpeta.

### 3.2 Prompt para copiar y pegar en Antigravity (Johan Sierra)

Abre la carpeta `Actividad5_NoSupervisado` en Antigravity, copia todo el bloque siguiente y pégalo tal cual:

```text
Estoy trabajando como Johan Sierra (integrante 3) en el proyecto del Grupo 6 ("Priorización de Mejoras de Producto y Servicio Postventa - Voz del Cliente") en este repositorio `Actividad5_NoSupervisado`.

Ya están listos en la raíz del proyecto:
- `db_pipeline.py` (pipeline MongoDB Atlas con `cargar_dataset_voc()`).
- `modelo_voc_grupo6.joblib` (artefacto entrenado por Yerson Bautista con TF-IDF, NMF, LDA, MiniBatchKMeans, etiquetas de tópicos y tablas de impacto).
- `Grupo6_VoC_No_Supervisado.ipynb` y `Grupo6_VoC_No_Supervisado.html`.
- `6_Proyectos_Decision_No_Supervisado_MongoDB (1).pdf` (en la página 4 están los requisitos y la rúbrica del Grupo 6).

Tu tarea es construir la aplicación Streamlit `app_voc.py` (**Monitor Ejecutivo de Voz del Cliente (VoC)**) conectada a `modelo_voc_grupo6.joblib` y en vivo a MongoDB Atlas (`db_pipeline.py`), enfocada en la toma de decisiones gerenciales (sin requerir que el usuario lea código):

1. **Pestaña 1 — Matriz de Impacto vs. Frecuencia y Priorización**:
   - Gráfico interactivo Plotly (burbujas/cuadrantes) de Frecuencia de reclamos vs. Impacto Económico Estimado por tópico crítico, con líneas de umbral para clasificar en: *Intervención Inmediata (Proveedores/Logística)*, *Monitoreo Activo* y *Baja Prioridad*.
   - Ranking de impacto económico estimado por tipo de reclamo y tabla ejecutiva descargable.

2. **Pestaña 2 — Pérdida de Recompra por Categoría y Calidad de Datos**:
   - Análisis interactivo por categoría (`Hogar`, `Electrónica`, `Ropa`, `Deportes`) mostrando tasa de recompra, calificación promedio, órdenes con insatisfacción recurrente e ingresos en riesgo.
   - Resumen de auditoría de datos sucios manejados desde MongoDB (`entrega_negativa`, `Sin Ciudad`, `precio_base` limpio).

3. **Pestaña 3 — Clasificador en Tiempo Real de Nuevas Reseñas**:
   - Formulario interactivo donde un analista o gerente ingresa el texto de una nueva reseña (y opcionalmente categoría, monto de orden y calificación), o selecciona ejemplos predefinidos.
   - Usa el vectorizador TF-IDF y el modelo ganador de `modelo_voc_grupo6.joblib` para clasificar la reseña en su tópico crítico en tiempo real, mostrar las probabilidades/pesos por tópico, el impacto económico estimado en riesgo y la **regla de negocio / acción recomendada** (ej. escalamiento a proveedor, ajuste de empaque, compensación postventa).

4. **Pestaña 4 — Simulador de Escenarios e Impacto (ROI) + Limitaciones**:
   - Sliders para que la gerencia simule qué pasa si reduce en X% las fallas de un tópico crítico o mejora la retención/recompra en una categoría: calcula ahorro/ingresos recuperados estimados, costo estimado de intervención y ROI proyectado.
   - Sección clara de **Limitaciones y Riesgos** de aplicar las políticas (cumpliendo el 35% de la rúbrica de Calidad de Decisión).

Finalmente, actualiza `README.md` si hace falta con las instrucciones exactas para ejecutar `app_voc.py`, y prueba que `streamlit run app_voc.py` arranque sin errores.
```

### 3.3 Comandos Git finales (Johan Sierra)

```powershell
# Probar la app antes de subir
streamlit run app_voc.py
# (Presiona Ctrl+C cuando confirmes que abre sin errores)

git status
git add app_voc.py README.md
git commit -m "feat: DSS Monitor Ejecutivo VoC en Streamlit conectado a joblib y MongoDB Atlas"
git push origin main
```

---

## Checklist Final Antes de la Sustentación

- [ ] `db_pipeline.py` ejecuta sin errores contra MongoDB Atlas.
- [ ] `Grupo6_VoC_No_Supervisado.ipynb` y `Grupo6_VoC_No_Supervisado.html` completos y actualizados.
- [ ] `modelo_voc_grupo6.joblib` generado y cargado correctamente por `app_voc.py`.
- [ ] `app_voc.py` funcional con las 4 pestañas, simulador de escenarios, clasificador en tiempo real y limitaciones/riesgos documentados.
