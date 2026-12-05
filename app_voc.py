"""Sebastian Sierra · Monitor Ejecutivo VoC. Ejecutar: streamlit run app_voc.py."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from db_pipeline import cargar_dataset_voc
from voc_logic import (cargar_artefacto, preparar_datos, resumir_topicos, resumir_categorias,
                       tablas_guardadas, auditar, priorizar, clasificar_resena, simular, csv_ejecutivo)

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'modelo_voc_grupo6.joblib'
COLORS = {'Intervención inmediata': '#B74347', 'Monitoreo activo': '#AD6B10',
          'Baja prioridad': '#207A6D', 'Sin observaciones': '#84919C'}
LABELS = {'topico': 'Tópico propuesto', 'resenas': 'Reseñas', 'exposicion': 'Exposición (u.m.)',
          'prioridad': 'Prioridad sugerida', 'sin_recompra_pct': 'Sin recompra observada (%)',
          'calificaciones_bajas_pct': 'Calificaciones bajas (%)', 'categoria': 'Categoría',
          'recompra_pct': 'Con compra posterior (%)', 'calificacion_media': 'Calificación media',
          'ticket_medio': 'Monto medio (u.m.)', 'ordenes_sin_recompra': 'Órdenes sin compra posterior',
          'ordenes_insatisfaccion_recurrente': 'Órdenes con insatisfacción recurrente',
          'clientes_insatisfaccion_recurrente': 'Clientes con insatisfacción recurrente'}
EXAMPLES = {
    'Escribir una reseña': '',
    'Calidad · ejemplo sintético': 'I expect better quality from this product. The material looks bad and does not meet my expectations.',
    'Entrega · ejemplo sintético': 'The order arrived after a long time. I had to wait all day and leave work to collect the package.',
    'Satisfacción · ejemplo sintético': 'The product is good and works well. I like the quality and would consider another order.'}


def numero(n, decimales=0):
    if n is None or pd.isna(n):
        return 'No disponible'
    return f'{float(n):,.{decimales}f}'.replace(',', '_').replace('.', ',').replace('_', '.')


def um(n):
    return numero(n) + ' u.m.'


def figura(fig, height=390):
    fig.update_layout(height=height, margin=dict(l=10,r=20,t=25,b=25),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#FFFFFF',
        font=dict(family='Arial, sans-serif',size=14,color='#183142'),
        legend=dict(orientation='h',yanchor='bottom',y=1.02,xanchor='left',x=0))
    fig.update_xaxes(gridcolor='#E8EDF3',zeroline=False)
    fig.update_yaxes(gridcolor='#E8EDF3',zeroline=False)
    return fig


@st.cache_resource(show_spinner=False)
def modelo(version):
    return cargar_artefacto(MODEL)


@st.cache_data(ttl=180, max_entries=2, show_spinner=False)
def datos_en_vivo(uri, version):
    df = preparar_datos(cargar_dataset_voc(uri=uri), modelo(version))
    return df, datetime.now(timezone.utc).isoformat()


def uri_configurada():
    try:
        return st.secrets.get('MONGODB_URI', '') or os.environ.get('MONGODB_URI', '')
    except FileNotFoundError:
        return os.environ.get('MONGODB_URI', '')


def tabla(tabla_df):
    st.dataframe(tabla_df.rename(columns=LABELS), hide_index=True, width='stretch',
        column_config={LABELS['exposicion']: st.column_config.NumberColumn(format='localized'),
                       LABELS['ticket_medio']: st.column_config.NumberColumn(format='%.2f'),
                       LABELS['calificacion_media']: st.column_config.NumberColumn(format='%.2f'),
                       LABELS['calificaciones_bajas_pct']: st.column_config.NumberColumn(format='%.1f %%'),
                       LABELS['sin_recompra_pct']: st.column_config.NumberColumn(format='%.1f %%'),
                       LABELS['recompra_pct']: st.column_config.NumberColumn(format='%.1f %%')})


def descarga(df, label, name, key):
    st.download_button(label, csv_ejecutivo(df.rename(columns=LABELS)), name,
                       mime='text/csv', key=key, icon=':material/download:')


def pestaña_priorizacion(topics, artifact):
    st.subheader('Qué revisar primero')
    st.write('Combina volumen de reseñas y exposición monetaria para organizar una revisión de producto, proveedores o logística.')
    a,b=st.columns(2)
    max_f=max(1,int(topics.resenas.max()))
    with a:
        threshold_f=st.slider('Umbral de frecuencia (reseñas)',0,max_f,
                              min(max_f,int(topics.resenas.median())),key='umbral_frecuencia')
    with b:
        threshold_i=st.number_input('Umbral de exposición (u.m.)',min_value=0.,
            value=float(round(topics.exposicion.median(),2)),step=1000.,key='umbral_impacto')
    priority=priorizar(topics,threshold_f,threshold_i)
    left,right=st.columns([1.65,1])
    with left, st.container(border=True):
        st.markdown('**Impacto frente a frecuencia**')
        if topics.resenas.sum():
            draw=priority[priority.resenas.gt(0)].copy()
            draw['tamano']=draw.calificaciones_bajas_pct.clip(lower=1)
            chart=px.scatter(draw,x='resenas',y='exposicion',size='tamano',size_max=55,
                color='prioridad',color_discrete_map=COLORS,hover_name='topico',
                hover_data={'sin_recompra_pct':':.1f','calificaciones_bajas_pct':':.1f','tamano':False},labels=LABELS)
            chart.add_vline(x=threshold_f,line_dash='dash',line_color='#7C8B98')
            chart.add_hline(y=threshold_i,line_dash='dash',line_color='#7C8B98')
            st.plotly_chart(figura(chart),width='stretch',key='matriz_impacto')
            st.caption('El área representa el porcentaje de calificaciones bajas. Las reseñas favorables también cuentan si no activas el filtro 1–2. Los umbrales son supuestos ajustables.')
        else:
            st.info('No hay reseñas con estos filtros. Amplía el periodo o selecciona otras categorías.')
    with right, st.container(border=True):
        st.markdown('**Ranking de exposición**')
        ranking=priority.sort_values('exposicion',ascending=True).copy()
        ranking['grupo']=ranking.topico_id.map(lambda t:f'Tópico {int(t)+1}')
        chart=px.bar(ranking,x='exposicion',y='grupo',color='prioridad',orientation='h',
                     hover_name='topico',color_discrete_map=COLORS,labels={**LABELS,'grupo':''})
        chart.update_layout(showlegend=False)
        st.plotly_chart(figura(chart),width='stretch',key='ranking_impacto')
    st.markdown('**Agenda de revisión**')
    tabla(priority.drop(columns='topico_id'))
    descarga(priority,'Descargar tabla ejecutiva','priorizacion_voc.csv','descarga_prioridad')
    options=list(artifact['topicos_labels'])
    selected=st.selectbox('Revisar una acción propuesta',options,
        format_func=lambda t:artifact['topicos_labels'][t]['etiqueta'],key='topico_accion')
    label=artifact['topicos_labels'][selected]
    st.info('Hipótesis de acción: '+label['regla_negocio']+'. Validar las reseñas y las palabras clave antes de asignar presupuesto.')
    st.caption('Palabras clave del modelo: '+', '.join(label['keywords'])+'. Los nombres de negocio fueron propuestos en el notebook; no constituyen etiquetas verificadas de defectos.')


def pestaña_recompra(categories, audit, saved):
    st.subheader('Dónde investigar la falta de recompra')
    st.write('Compara categorías y comprueba la calidad de la base que sustenta las decisiones.')
    choices=['Todas']+categories.categoria.tolist()
    chosen=st.selectbox('Categoría a revisar',choices,key='categoria_detalle')
    view=categories if chosen=='Todas' else categories[categories.categoria.eq(chosen)]
    left,right=st.columns([1.2,1])
    with left,st.container(border=True):
        chart=px.bar(view,x='categoria',y='recompra_pct',color='categoria',
                     color_discrete_sequence=['#11766E','#446CA4','#9471B5','#BC8544'],labels=LABELS)
        chart.update_layout(showlegend=False)
        chart.update_yaxes(range=[0,100])
        st.plotly_chart(figura(chart,330),width='stretch',key='recompra_categoria')
    with right,st.container(border=True):
        st.markdown('**Indicadores de la selección**')
        count=int(view.resenas.sum())
        rep=float(np.average(view.recompra_pct,weights=view.resenas)) if count else 0.
        st.metric('Con compra posterior observada',numero(rep,1)+' %')
        st.metric('Exposición histórica asociada',um(view.exposicion.sum()))
        repeated=view.ordenes_insatisfaccion_recurrente
        st.metric('Órdenes con insatisfacción recurrente',numero(repeated.sum()) if repeated.notna().any() else 'Requiere conexión')
    tabla(view)
    st.caption('Recurrente = al menos dos órdenes con nota 1–2 del mismo cliente y categoría dentro de la selección. No se muestran identificadores. La recompra es cualquier compra posterior del cliente; no necesariamente en la misma categoría ni entregada. No comprar de nuevo durante el periodo observado no prueba abandono definitivo.')
    st.caption('La categoría principal es la primera referencia conservada por el pipeline de origen; no está garantizado que sea la de mayor importe. Una orden con varias categorías solo se atribuye a esa categoría principal.')
    descarga(view,'Descargar análisis por categoría','recompra_categorias.csv','descarga_categorias')
    st.divider()
    st.markdown('**Auditoría de la extracción completa**')
    if audit:
        c1,c2,c3,c4=st.columns(4)
        c1.metric('Entregas negativas marcadas',numero(audit['entregas_negativas']))
        c2.metric('Órdenes con «Sin Ciudad»',numero(audit['sin_ciudad']))
        c3.metric('Sin precio medio disponible',numero(audit['precios_no_disponibles']))
        c4.metric('Montos cero tras el pipeline',numero(audit['montos_cero_pipeline']))
        st.caption('Las entregas negativas quedan marcadas y su duración limpia es nula. Los precios de catálogo se convierten a número en MongoDB. El precio medio puede ocultar ítems sin precio; el pipeline no conserva el conteo individual de conversiones fallidas. Los montos originalmente nulos se convierten a cero en el pipeline y no pueden distinguirse aquí de ceros reales.')
        with st.expander('Ver controles adicionales'):
            st.write({'Reseñas en la extracción':audit['resenas'],'Órdenes únicas':audit['ordenes_unicas'],
                'Montos inválidos tras la extracción':audit['montos_no_validos'],
                'Calificaciones inválidas':audit['calificaciones_no_validas'],
                'Sin señal textual':audit['sin_senal_textual']})
    else:
        st.info('El artefacto guarda los resúmenes comerciales, pero no todos los conteos de auditoría ni la recurrencia por cliente. Conecta MongoDB para calcularlos; no se sustituyen por cero.')


def cargar_ejemplo():
    st.session_state.resena_texto=EXAMPLES[st.session_state.ejemplo_resena]
    st.session_state.pop('ultimo_analisis',None)


def pestaña_clasificador(artifact,topics,categories):
    st.subheader('Una reseña nueva, una revisión informada')
    st.write('Escribe en inglés: el vocabulario fue entrenado con reseñas en ese idioma. El modelo no realiza traducción ni análisis de sentimiento.')
    st.selectbox('Ejemplo de entrada',list(EXAMPLES),key='ejemplo_resena',on_change=cargar_ejemplo)
    if 'resena_texto' not in st.session_state:
        st.session_state.resena_texto=''
    with st.form('clasificar_resena'):
        st.text_area('Reseña en inglés',height=135,key='resena_texto',max_chars=5000,
                     placeholder='Describe the product, delivery or service experience…')
        c1,c2,c3=st.columns(3)
        category=c1.selectbox('Categoría (contexto)', ['Sin especificar']+categories.categoria.tolist(),key='categoria_nueva')
        rating=c2.selectbox('Calificación (opcional)',['Sin calificación',1,2,3,4,5],key='nota_nueva')
        amount=c3.number_input('Monto de referencia (u.m.; 0 = omitir)',min_value=0.,value=0.,step=50.,key='monto_nuevo')
        submitted=st.form_submit_button('Analizar reseña',type='primary',icon=':material/manage_search:')
    if submitted:
        result=clasificar_resena(artifact,st.session_state.resena_texto)
        result.update(categoria=category,nota=rating,monto=float(amount))
        st.session_state.ultimo_analisis=result
    result=st.session_state.get('ultimo_analisis')
    if not result:
        return
    if not result['valida']:
        st.warning(result['motivo']);return
    st.markdown('**Último análisis enviado**')
    st.success('Asignación textual propuesta: '+result['etiqueta'])
    c1,c2=st.columns([1.2,1])
    with c1,st.container(border=True):
        weights=pd.DataFrame({'Tópico':[artifact['topicos_labels'][i]['etiqueta'] for i in range(len(result['pesos']))],
                              'Peso relativo (%)':result['pesos']*100})
        chart=px.bar(weights,x='Peso relativo (%)',y='Tópico',orientation='h',color_discrete_sequence=['#11766E'])
        chart.update_xaxes(range=[0,100])
        st.plotly_chart(figura(chart,330),width='stretch',key='pesos_nueva_resena')
        st.caption('Pesos NMF normalizados: no son probabilidades calibradas ni confianza de que exista un defecto.')
    with c2,st.container(border=True):
        st.markdown('**Siguiente acción sugerida**')
        if isinstance(result['nota'],int) and result['nota']>=4:
            st.write('La calificación es favorable. Revisa el texto antes de abrir un reclamo o intervenir un proveedor.')
        else:
            st.write(result['regla']+'. Confirmar primero el caso con un analista.')
        st.caption('Palabras clave del tópico: '+', '.join(result['keywords']))
        st.caption('Cobertura de términos y bigramas de entrada: '+numero(result['cobertura']*100,1)+' %. La cobertura no mide exactitud semántica.')
        reference=topics[topics.topico_id.eq(result['topico_id'])]
        if result['monto']>0 and len(reference) and reference.iloc[0].resenas>0:
            rate=float(reference.iloc[0].sin_recompra_pct)/100
            st.metric('Exposición orientativa del escenario',um(result['monto']*rate))
            st.caption('Monto introducido × tasa descriptiva de no-recompra del tópico en la selección. No es una predicción individual de pérdida ni una compensación recomendada.')
        else:
            st.caption('Introduce un monto mayor que cero para ver un escenario monetario, si el tópico tiene datos en la selección.')
    st.caption('La categoría, el monto y la calificación aportan contexto gerencial; no modifican el tópico, que se asigna únicamente a partir del texto. Las etiquetas de negocio necesitan validación humana con ejemplos reales.')


def pestaña_simulador(topics,categories,artifact):
    st.subheader('Antes de invertir, prueba los supuestos')
    st.write('Explora un escenario hipotético sobre la exposición histórica. No equivale a una previsión causal de ingresos.')
    mode=st.radio('Unidad del escenario',['Tópico','Categoría'],horizontal=True,key='unidad_simulador')
    if mode=='Tópico':
        selected=st.selectbox('Tópico del escenario',topics.topico_id.tolist(),
            format_func=lambda i:artifact['topicos_labels'][i]['etiqueta'],key='topico_simulador')
        exposure=float(topics.loc[topics.topico_id.eq(selected),'exposicion'].sum())
    else:
        selected=st.selectbox('Categoría del escenario',categories.categoria.tolist(),key='categoria_simulador')
        exposure=float(categories.loc[categories.categoria.eq(selected),'exposicion'].sum())
    st.caption('Base de exposición seleccionada: '+um(exposure)+'. Se simula una unidad a la vez; tópicos y categorías se solapan y no deben sumarse.')
    c1,c2=st.columns(2)
    reduction=c1.slider('Reducción de fallas / fracción de exposición abordada (%)',0,100,20,key='reduccion')/100
    retention=c2.slider('Recuperación de recompra en casos abordados (%)',0,100,25,key='recuperacion')/100
    c3,c4=st.columns(2)
    margin=c3.slider('Margen de contribución supuesto (%)',0,100,30,key='margen')/100
    cost=c4.number_input('Costo total de intervención (u.m.)',min_value=0.,value=5000.,step=500.,key='costo')
    result=simular(exposure,reduction,retention,margin,cost)
    a,b,c,d=st.columns(4)
    a.metric('Ingresos potenciales recuperados',um(result['ingresos_potenciales']))
    b.metric('Contribución antes del costo',um(result['contribucion']))
    c.metric('Resultado neto del escenario',um(result['resultado_neto']))
    d.metric('ROI proyectado',numero(result['roi_pct'],1)+' %' if result['roi_pct'] is not None else 'No definido')
    if cost==0:
        st.info('El ROI no se define con costo cero. Los ingresos y la contribución sí se calculan.')
    elif result['resultado_neto']<0:
        st.warning('Con estos supuestos, la contribución no cubre el costo de intervención.')
    else:
        st.info('Costo máximo de equilibrio bajo estos supuestos: '+um(result['costo_equilibrio'])+'. Validar la tasa de recuperación mediante un piloto.')
    sensitivity=[]
    for value in [0,10,25,50,75,100]:
        s=simular(exposure,reduction,value/100,margin,cost)
        sensitivity.append({'Recuperación supuesta (%)':value,'Resultado neto (u.m.)':s['resultado_neto']})
    chart=px.line(pd.DataFrame(sensitivity),x='Recuperación supuesta (%)',y='Resultado neto (u.m.)',
                  markers=True,color_discrete_sequence=['#11766E'])
    chart.add_hline(y=0,line_dash='dash',line_color='#B74347')
    st.plotly_chart(figura(chart,290),width='stretch',key='sensibilidad_roi')
    with st.expander('Fórmulas y supuestos',expanded=False):
        st.markdown('Ingresos potenciales = exposición × fracción abordada × recuperación supuesta.  \nContribución = ingresos potenciales × margen.  \nResultado neto = contribución − costo.  \nROI = resultado neto / costo × 100, si costo > 0.')
        st.write('Se supone una oportunidad de compra de importe comparable al histórico por caso, sin horizonte fijo, descuento financiero ni efectos secundarios. El margen y el costo son entradas del usuario; el dataset no proporciona esos parámetros ni confirma la divisa. «u.m.» significa unidades monetarias de referencia.')
    with st.expander('Limitaciones y riesgos de las decisiones',expanded=True):
        st.markdown('''
        - **Exposición, no pérdida confirmada.** La base suma montos históricos de órdenes sin otra compra posterior observada; no son ventas futuras que se hayan perdido ni necesariamente reclamos.
        - **Observación limitada.** Las órdenes recientes tienen menos tiempo para mostrar recompra. No hay ventana de seguimiento uniforme ni evaluación causal de insatisfacción.
        - **Muestra con reseña.** Quienes no escriben no están representados. El texto no basta para identificar defectos reales.
        - **Tópicos por validar.** Los nombres de negocio y las reglas son propuestas. Algunas palabras clave son genéricas; el ARI reportado entre semillas es bajo. No se deben automatizar sanciones, compensaciones o cambios de proveedor.
        - **Calidad y atribución.** La categoría principal depende del primer ítem del pipeline; los montos nulos se vuelven cero y el promedio de precios no audita todos los ítems.
        - **Decisión gradual.** Revisar una muestra, acordar la acción y el presupuesto con responsables, ejecutar un piloto y medir recompra, costo y margen antes de ampliar la política.
        ''')
    with st.expander('Evaluación técnica entregada por Persona 2'):
        metrics=artifact['metricas_comparacion']
        st.write({'Tópicos NMF':metrics['k_optimo'], 'Silueta de MiniBatchKMeans':round(metrics['kmeans_silhouette'],3),
                  'Davies–Bouldin de MiniBatchKMeans':round(metrics['kmeans_davies_bouldin'],3),
                  'ARI medio entre semillas de MiniBatchKMeans':round(metrics['kmeans_estabilidad_ari_promedio'],3)})
        st.caption('La silueta y Davies–Bouldin corresponden al agrupamiento sobre la representación NMF, no a exactitud del clasificador de reseñas. El notebook compara k=4–8 y reporta avisos de convergencia en la búsqueda; el NMF final entregado completó '+str(artifact['nmf_model'].n_iter_)+' iteraciones de '+str(artifact['nmf_model'].max_iter)+'. No se reentrena desde la app.')


def main():
    st.set_page_config(page_title='Voz del Cliente · Grupo 6',page_icon=':material/forum:',layout='wide')
    st.markdown('''<style>
    .stApp{font-family:Inter,Arial,sans-serif} .block-container{max-width:1440px;padding-top:4rem;padding-bottom:3rem}
    h1{font-size:2.4rem!important;letter-spacing:-.06rem}h2{letter-spacing:-.03rem}
    div[data-testid="stMetric"]{background:#fff;border:1px solid #DDE5ED;border-radius:12px;padding:18px 20px}
    div[data-testid="stMetricLabel"]{font-size:.9rem}div[data-testid="stMetricValue"]{font-size:1.7rem}
    button[data-baseweb="tab"]{font-size:.95rem;padding:12px 10px}
    @media(max-width:1000px){
      div[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important}
      div[data-testid="stHorizontalBlock"]>div[data-testid="stColumn"]{flex:1 1 calc(50% - 1rem)!important;width:calc(50% - 1rem)!important;min-width:0!important}
    }
    @media(max-width:640px){
      div[data-testid="stHorizontalBlock"]>div[data-testid="stColumn"]{flex-basis:100%!important;width:100%!important}
      h1{font-size:2rem!important}
    }
    </style>''',unsafe_allow_html=True)
    st.caption('GRUPO 6 · CALIDAD DE PRODUCTO, CX Y POSTVENTA')
    st.title('Monitor ejecutivo de Voz del Cliente')
    st.write('Prioriza señales en las reseñas, explora la recompra y evalúa acciones antes de asignar presupuesto.')
    if not MODEL.is_file():
        st.error('Falta modelo_voc_grupo6.joblib. Incorpora la entrega de Persona 2 antes de abrir la aplicación.');st.stop()
    version=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    try:
        artifact=modelo(version)
    except Exception as error:
        st.error('No se pudo cargar el artefacto: '+str(error));st.stop()
    uri=uri_configurada()
    with st.sidebar:
        st.markdown('### Base de análisis')
        source=st.radio('Fuente de datos',['MongoDB Atlas','Artefacto guardado'],index=0 if uri else 1,key='fuente_datos')
        st.caption('Modelo NMF guardado · '+str(artifact['metricas_comparacion']['k_optimo'])+' tópicos')
        st.caption('Entrenamiento UTC: '+artifact['fecha_entrenamiento'][:19].replace('T',' '))
        if st.button('Actualizar datos',icon=':material/refresh:',key='actualizar'):
            datos_en_vivo.clear()
            st.session_state.pop('ultimo_analisis',None)
        st.caption('Lectura con caché de hasta 3 minutos. La app no modifica órdenes ni reentrena modelos.')
    df=None;loaded=None;audit=None
    if source=='MongoDB Atlas':
        if not uri:
            st.warning('Configura MONGODB_URI en .env o Secrets para leer Atlas. Se muestran los resultados guardados.')
        else:
            try:
                with st.spinner('Consultando MongoDB y asignando tópicos con el modelo guardado…'):
                    df,loaded=datos_en_vivo(uri,version)
                    audit=auditar(df)
            except Exception:
                # Los errores de conexión pueden incorporar host o credenciales. No se muestran.
                st.warning('No se pudo consultar MongoDB. Se muestran las tablas del artefacto; revisa la conexión y actualiza los datos.')
    saved=df is None
    if saved:
        topics,categories=tablas_guardadas(artifact)
        st.caption('RESULTADOS GUARDADOS · Las tablas corresponden al entrenamiento; la auditoría en vivo y la recurrencia por cliente no están disponibles.')
    else:
        with st.sidebar:
            st.divider();st.markdown('### Selección de reseñas')
            choices=sorted(df.categoria_principal.unique().tolist())
            chosen=st.multiselect('Categorías',choices,default=choices,key='categorias_globales')
            dates=st.date_input('Periodo de órdenes',value=(audit['fecha_min'].date(),audit['fecha_max'].date()),
                min_value=audit['fecha_min'].date(),max_value=audit['fecha_max'].date(),key='periodo_global')
            low=st.checkbox('Solo calificaciones bajas (1–2)',value=False,key='solo_bajas')
        if len(dates)!=2:
            st.info('Completa la fecha inicial y final para aplicar el periodo.');st.stop()
        selected=df[df.categoria_principal.isin(chosen) & df.fecha_orden.dt.date.between(*dates)].copy()
        if low:selected=selected[selected.baja]
        topics=resumir_topicos(selected,artifact)
        categories=resumir_categorias(selected) if len(selected) else tablas_guardadas(artifact)[1].iloc[:0].copy()
        # Mantener categorías seleccionables en los formularios aun con una selección vacía.
        if categories.empty:
            categories=tablas_guardadas(artifact)[1].copy()
            for col in ['resenas','recompra_pct','sin_recompra_pct','exposicion','calificaciones_bajas_pct']:
                categories[col]=0
            categories['ordenes_insatisfaccion_recurrente']=0
            categories['clientes_insatisfaccion_recurrente']=0
            categories['calificacion_media']=np.nan
        st.caption('MONGODB EN VIVO · Última lectura UTC: '+loaded[:19].replace('T',' ')+
                   ' · Corte observado: '+str(audit['fecha_max'].date())+' · '+numero(len(selected))+' reseñas en la selección.')
    total=int(topics.resenas.sum())
    exposure=float(topics.exposicion.sum())
    low_pct=float(np.average(topics.calificaciones_bajas_pct,weights=topics.resenas)) if total else 0.
    no_repeat=float(np.average(topics.sin_recompra_pct,weights=topics.resenas)) if total else 0.
    if not saved:
        total=len(selected)
        exposure=float(selected.exposicion.sum())
        low_pct=float(selected.baja.mean()*100) if total else 0.
        no_repeat=float(selected.sin_recompra.mean()*100) if total else 0.
        if selected.topico_id.eq(-1).any():
            st.warning(numero(selected.topico_id.eq(-1).sum())+' reseñas no tienen señal textual suficiente. Se incluyen en el resumen por categoría, pero no se asignan a un tópico ni se incluyen en la matriz de tópicos.')
    a,b,c,d=st.columns(4)
    a.metric('Reseñas en análisis',numero(total))
    b.metric('Calificaciones bajas',numero(low_pct,1)+' %')
    c.metric('Sin compra posterior observada',numero(no_repeat,1)+' %')
    d.metric('Exposición histórica asociada',um(exposure))
    st.caption('La exposición es un indicador descriptivo de montos sin recompra observada, no una pérdida confirmada. Los nombres de tópicos y las acciones requieren revisión humana.')
    tabs=st.tabs(['Priorización','Recompra y calidad','Nueva reseña','Escenarios y límites'])
    with tabs[0]:pestaña_priorizacion(topics,artifact)
    with tabs[1]:pestaña_recompra(categories,audit,saved)
    with tabs[2]:pestaña_clasificador(artifact,topics,categories)
    with tabs[3]:pestaña_simulador(topics,categories,artifact)
    st.divider()
    st.caption('Briam Torres · Base MongoDB | Yerson Bautista · NLP y modelos | Sebastian Sierra · DSS Streamlit. Proyecto académico de apoyo a decisiones; no ejecuta políticas sobre clientes.')


if __name__=='__main__':
    main()
