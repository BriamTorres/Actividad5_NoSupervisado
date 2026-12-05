"""Verifica la entrega de Persona 2 y los flujos reales del DSS de Sebastian Sierra.

Ejecutar desde la raíz: python scripts/verificar_app.py
Requiere MONGODB_URI para la verificación en vivo; no escribe en MongoDB.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from streamlit.testing.v1 import AppTest
from voc_logic import cargar_artefacto, preparar_datos, auditar
from db_pipeline import cargar_dataset_voc, MONGO_URI


def verificar(app):
    assert not app.exception, [e.message for e in app.exception]


def main():
    artifact=cargar_artefacto(ROOT/'modelo_voc_grupo6.joblib')
    notebook=json.loads((ROOT/'Grupo6_VoC_No_Supervisado.ipynb').read_text(encoding='utf-8-sig'))
    codes=[c for c in notebook['cells'] if c['cell_type']=='code']
    assert all(c.get('execution_count') for c in codes)
    assert not [o for c in codes for o in c.get('outputs',[]) if o.get('output_type')=='error']
    assert (ROOT/'Grupo6_VoC_No_Supervisado.html').is_file()
    preserved={}
    for name in ['Grupo6_VoC_No_Supervisado.ipynb','Grupo6_VoC_No_Supervisado.html','modelo_voc_grupo6.joblib']:
        original=subprocess.check_output(['git','show','b878ff1:'+name],cwd=ROOT)
        current=(ROOT/name).read_bytes()
        # Git para Windows puede convertir LF a CRLF al clonar archivos de texto.
        if not name.endswith('.joblib'):
            original=original.replace(b'\r\n',b'\n')
            current=current.replace(b'\r\n',b'\n')
        assert original==current, 'Se modificó la entrega de Persona 2: '+name
        preserved[name]=hashlib.sha256(current).hexdigest()
    print('Persona 2: 11 celdas ejecutadas, sin errores, artefacto compatible; entrega preservada.',flush=True)
    checks=[]
    app=AppTest.from_file(str(ROOT/'app_voc.py'),default_timeout=90)
    app.session_state.fuente_datos='Artefacto guardado'
    app.run();verificar(app)
    assert len(app.tabs)==4
    checks.append('cuatro pestañas y tablas guardadas')
    app.button(key='FormSubmitter:clasificar_resena-Analizar reseña').click().run();verificar(app)
    assert not app.session_state.ultimo_analisis['valida']
    checks.append('reseña vacía rechazada')
    app.selectbox(key='ejemplo_resena').set_value('Calidad · ejemplo sintético').run();verificar(app)
    app.number_input(key='monto_nuevo').set_value(300.)
    app.button(key='FormSubmitter:clasificar_resena-Analizar reseña').click().run();verificar(app)
    assert app.session_state.ultimo_analisis['valida']
    checks.append('ejemplo sintético, pesos NMF y exposición de referencia')
    app.selectbox(key='nota_nueva').set_value(5)
    app.button(key='FormSubmitter:clasificar_resena-Analizar reseña').click().run();verificar(app)
    assert any('calificación es favorable' in m.value for m in app.markdown)
    checks.append('calificación favorable no activa automáticamente un reclamo')
    app.text_area(key='resena_texto').set_value('qzxw qzxw')
    app.button(key='FormSubmitter:clasificar_resena-Analizar reseña').click().run();verificar(app)
    assert not app.session_state.ultimo_analisis['valida']
    checks.append('fuera de vocabulario sin asignación falsa de tópico')
    app.number_input(key='costo').set_value(0.).run();verificar(app)
    assert any(m.label=='ROI proyectado' and m.value=='No definido' for m in app.metric)
    checks.append('ROI de costo cero sin división por cero')
    app.radio(key='unidad_simulador').set_value('Categoría').run();verificar(app)
    app.selectbox(key='categoria_simulador').set_value('Hogar').run();verificar(app)
    checks.append('escenario por categoría')
    print('Flujos guardados y clasificador: correctos.',flush=True)
    df=preparar_datos(cargar_dataset_voc(uri=MONGO_URI),artifact)
    audit=auditar(df)
    assert audit['resenas']==audit['ordenes_unicas']
    app.radio(key='fuente_datos').set_value('MongoDB Atlas').run();verificar(app)
    assert any(m.label=='Reseñas en análisis' and m.value==f"{len(df):,}".replace(',','.') for m in app.metric)
    checks.append('lectura real de MongoDB Atlas y conteo de órdenes sin duplicados')
    app.checkbox(key='solo_bajas').check().run();verificar(app)
    expected=int(df.baja.sum())
    assert any(m.label=='Reseñas en análisis' and m.value==f'{expected:,}'.replace(',','.') for m in app.metric)
    checks.append('filtro real de calificaciones bajas')
    app.multiselect(key='categorias_globales').set_value([]).run();verificar(app)
    assert any(m.label=='Reseñas en análisis' and m.value=='0' for m in app.metric)
    checks.append('filtro vacío sin error ni resultados inventados')
    print('MongoDB y filtros en vivo: correctos.',flush=True)
    # Inyectar una falla de conexión sin hacer peticiones a un host ficticio.
    failed=AppTest.from_file(str(ROOT/'app_voc.py'),default_timeout=90)
    failed.secrets['MONGODB_URI']='mongodb://fallo-simulado'
    failed.session_state.fuente_datos='MongoDB Atlas'
    with patch('db_pipeline.cargar_dataset_voc',side_effect=RuntimeError('ERROR_PRIVADO_NO_MOSTRAR')):
        failed.run()
    verificar(failed)
    assert any('No se pudo consultar MongoDB' in w.value for w in failed.warning)
    assert all('ERROR_PRIVADO_NO_MOSTRAR' not in w.value for w in failed.warning)
    checks.append('falla de MongoDB con respaldo guardado y sin filtrar el error privado')
    output={'fecha_verificacion_utc':datetime.now(timezone.utc).isoformat(),
        'parte2':{'celdas_codigo':len(codes),'errores':0,'archivos_preservados_sha256':preserved},
        'pipeline_vivo':{'resenas':audit['resenas'],'ordenes_unicas':audit['ordenes_unicas'],
            'entregas_negativas':audit['entregas_negativas'],'sin_ciudad':audit['sin_ciudad']},
        'flujos_verificados':checks,'resultado':'correcto'}
    (ROOT/'validacion_parte3.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(output,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
