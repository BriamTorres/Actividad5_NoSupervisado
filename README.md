# Grupo 6 · Monitor Ejecutivo de Voz del Cliente (VoC)

Proyecto grupal de **Priorización de Mejoras de Producto y Servicio Postventa**, sobre `ecommerce_taller` en MongoDB Atlas.

| Integrante | Entrega |
| --- | --- |
| Briam Torres · Persona 1 | Conexión y agregación en MongoDB, auditoría y estructura inicial. |
| Yerson Bautista · Persona 2 | TF-IDF, NMF, LDA, MiniBatchKMeans, validación, notebook ejecutado, HTML y modelo. |
| Sebastian Sierra | Aplicación Streamlit, reglas de decisión, simulador, pruebas e integración. |

Repositorio de trabajo: https://github.com/BriamTorres/Actividad5_NoSupervisado

## Estado de las partes 1 y 2

Se verificó la entrega recibida en `b878ff1`: notebook con **11 celdas de código ejecutadas y cero salidas de error**, HTML exportado y `modelo_voc_grupo6.joblib` compatible. La lectura actual de Atlas devuelve **1.353 órdenes únicas con reseña**, 85 entregas negativas marcadas y 43 órdenes con ciudad `Sin Ciudad`. El notebook, el HTML y el artefacto de Yerson se conservan sin cambios; la comprobación contempla la conversión LF/CRLF de Git en Windows.

El NMF final tiene 4 tópicos y completó 94 iteraciones de un máximo de 500. La búsqueda del notebook contiene avisos de convergencia para algunos candidatos. MiniBatchKMeans reporta silueta 0,465, Davies–Bouldin 0,715 y ARI medio entre semillas 0,293: son métricas internas, no exactitud semántica del clasificador.

## Aplicación de Sebastian Sierra

`app_voc.py` carga el artefacto de Persona 2 **sin reentrenarlo** y consulta Atlas a través de `db_pipeline.cargar_dataset_voc()`. Incluye cuatro pestañas:

1. **Priorización:** matriz interactiva de frecuencia y exposición monetaria, umbrales ajustables, ranking, agenda de revisión, palabras clave y descarga CSV.
2. **Recompra y calidad:** comparación por categoría, notas medias, falta de recompra, recurrencia de calificaciones bajas y auditoría de la extracción completa.
3. **Nueva reseña:** formulario con ejemplos sintéticos, clasificación NMF de texto en inglés, pesos relativos, contexto opcional y acción propuesta. Rechaza texto vacío, entradas demasiado largas y reseñas sin señal en el vocabulario; no las asigna automáticamente al primer tópico.
4. **Escenarios y límites:** supuestos de intervención, recuperación de recompra, margen y costo; ingresos potenciales, contribución, resultado neto, ROI, punto de equilibrio y sensibilidad. Muestra limitaciones y métricas del modelo.

El modo **MongoDB Atlas** permite filtrar categorías, periodo y calificaciones 1–2. La caché dura hasta tres minutos; **Actualizar datos** fuerza una nueva lectura. Si no hay conexión, se identifican explícitamente los resultados guardados del artefacto. En ese modo, no se inventan conteos de auditoría ni recurrencia por cliente.

En la base actual hay **tres reseñas sin señal textual suficiente** al aplicar el vectorizador y NMF guardados. La app no las fuerza a un tópico. El notebook original usaba `argmax`, que asigna cero en un vector de pesos nulos; por ello, la frecuencia del primer tópico puede diferir entre el reporte guardado y la inferencia en vivo. La app lo informa y conserva las reseñas en los totales por categoría. No modifica la entrega de Persona 2.

## Instalación y ejecución

Desde la raíz de **este** repositorio (`Actividad5_NoSupervisado`), con Python 3.13:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

El artefacto se verificó con **scikit-learn 1.9.1**, fijado en `requirements.txt`. La aplicación se probó con Streamlit 1.68.0, Plotly 7.2.0, pandas 3.1.2, NumPy 2.5.5 y joblib 1.6.0. Carga únicamente el `.joblib` de confianza incluido en el repositorio; no se admiten cargas arbitrarias de modelos.

### Configuración local

Copia `.env.example` a `.env` y configura la URI de solo lectura facilitada por el docente:

```text
MONGODB_URI=mongodb+srv://USUARIO:CONTRASENA@CLUSTER.mongodb.net/
```

`.env` queda excluido de Git. La URI que estaba incrustada en la base se trasladó a configuración local; no se repite en código ni en mensajes de error. La conexión verifica TLS con `certifi` y la app solo realiza operaciones de lectura.

```powershell
# Comprobar el pipeline de origen
& .\.venv\Scripts\python.exe db_pipeline.py
# Abrir la aplicación
& .\.venv\Scripts\python.exe -m streamlit run app_voc.py
```

Abre la URL local que muestre Streamlit (normalmente http://localhost:8501). Para cambiar de puerto, añade `--server.port 8503`. Detén el servidor con Ctrl+C.

### Publicación en Streamlit Community Cloud

La aplicación está preparada para publicar desde este repositorio, con **`app_voc.py`** como archivo principal. En la configuración de Secrets del servicio añade `MONGODB_URI` con tu URI autorizada. La app prioriza Secrets sobre `.env`. Conserva `modelo_voc_grupo6.joblib`, `db_pipeline.py`, `voc_logic.py` y `requirements.txt` junto a la app.

El despliegue en Community Cloud requiere iniciar sesión y configurar el servicio; un push a GitHub por sí solo no publica una aplicación Streamlit. GitHub Pages sirve el reporte HTML del notebook, pero no ejecuta Python.

## Definiciones para interpretar las decisiones

- **Exposición histórica asociada:** suma de `total_orden` de órdenes con reseña sin otra orden posterior observada del cliente. Se expresa en **u.m.** porque la base no confirma divisa. No es una pérdida contable ni una predicción de ingresos futuros.
- **Frecuencia:** cuenta reseñas asignadas a cada tópico; incluye notas favorables salvo que se active el filtro 1–2. El nombre original `frecuencia_reclamos` del artefacto no convierte automáticamente todas las reseñas en reclamos.
- **Recompra:** cualquier orden posterior del cliente según el pipeline; puede pertenecer a otra categoría o estar cancelada. No hay ventana de seguimiento uniforme y las órdenes recientes tienen menos oportunidad de repetir compra.
- **Insatisfacción recurrente:** dos o más órdenes con nota 1–2 del mismo cliente en la misma categoría y selección. Se muestran conteos agregados, sin identificadores ni comentarios individuales.
- **Categoría principal:** primera referencia conservada por el pipeline, no necesariamente la de mayor importe. Las órdenes con varios productos no se duplican al sumar exposición.
- **Pesos NMF:** se normalizan por fila para facilitar lectura. No son probabilidades calibradas, ni confianza de que exista un defecto. Los nombres de negocio y acciones del artefacto son propuestas que requieren validación con reseñas reales; varias palabras clave son genéricas.
- **Calidad de datos:** el pipeline convierte montos originalmente nulos a cero y promedia precios de ítems. La app muestra lo observable, pero no puede reconstruir el faltante original ni auditar todos los ítems a partir del promedio.

### Simulador

```text
Ingresos potenciales = exposición × fracción abordada × recuperación supuesta
Contribución = ingresos potenciales × margen supuesto
Resultado neto = contribución − costo de intervención
ROI (%) = resultado neto / costo × 100, solo si costo > 0
```

Con costo cero se informa **ROI no definido**. Se supone una oportunidad de compra comparable al importe histórico por caso; no se modelan horizonte, descuento financiero ni costos indirectos. No deben sumarse escenarios por tópico y categoría, porque describen órdenes que se solapan. Antes de ampliar una política: revisar casos, acordar presupuesto, ejecutar un piloto y medir costo, margen y recompra.

## Verificación reproducible

```powershell
# Reglas, normalización de pesos, casos sin señal, ROI y conteos sin duplicación
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
# Contrato de Persona 2, conexión real y formularios de Streamlit
& .\.venv\Scripts\python.exe scripts/verificar_app.py
```

`validacion_parte3.json` registra los controles agregados y las huellas de los entregables de Persona 2. Las pruebas no entrenan ni escriben en Atlas. `scripts/verificar_app.py` requiere la URI configurada para comprobar el modo en vivo y simula una falla de conexión para verificar el respaldo y la protección de errores privados.

## Archivos principales

- `db_pipeline.py`: pipeline de Briam, con configuración de conexión por entorno para la aplicación.
- `Grupo6_VoC_No_Supervisado.ipynb` y `.html`: análisis de Yerson.
- `modelo_voc_grupo6.joblib`: vectorizador, modelos y tablas agregadas de Yerson.
- `app_voc.py`: interfaz Streamlit de Johan.
- `voc_logic.py`: inferencia, resúmenes y cálculos de negocio de Sebastian Sierra.
- `tests/test_voc.py` y `scripts/verificar_app.py`: controles de Sebastian Sierra.
- `GUIA_COLABORACION_PROMPTS.md`: división original del trabajo.
- `6_Proyectos_Decision_No_Supervisado_MongoDB (1).pdf`: enunciado y rúbrica del docente; grupo 6 en página 4.
