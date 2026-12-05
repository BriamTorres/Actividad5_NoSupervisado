"""Pruebas de reglas y cálculos del DSS; no modifican la base ni el artefacto."""
import unittest
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from voc_logic import (cargar_artefacto, clasificar_resena, preparar_datos, resumir_categorias,
                       resumir_topicos, priorizar, simular, csv_ejecutivo)


class VocTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact=cargar_artefacto(Path(__file__).resolve().parents[1]/'modelo_voc_grupo6.joblib')

    def test_clasificador_rechaza_vacio_y_vocabulario_ajeno(self):
        for text in ['', '   ', 'qzxw qzxw', '123 !!!', 'x'*5001]:
            self.assertFalse(clasificar_resena(self.artifact,text)['valida'])

    def test_pesos_finitos_normalizados(self):
        # Términos realmente presentes en el artefacto, sin suponer una etiqueta de negocio.
        text=' '.join(v['keywords'][0] for v in self.artifact['topicos_labels'].values())
        result=clasificar_resena(self.artifact,text)
        self.assertTrue(result['valida'])
        self.assertTrue(np.isfinite(result['pesos']).all())
        self.assertAlmostEqual(result['pesos'].sum(),1)

    def test_roi_y_equilibrio(self):
        r=simular(1000,.5,.4,.3,20)
        self.assertAlmostEqual(r['ingresos_potenciales'],200)
        self.assertAlmostEqual(r['contribucion'],60)
        self.assertAlmostEqual(r['resultado_neto'],40)
        self.assertAlmostEqual(r['roi_pct'],200)
        self.assertIsNone(simular(1000,.5,.4,.3,0)['roi_pct'])
        self.assertEqual(simular(0,1,1,1,20)['resultado_neto'],-20)
        self.assertEqual(simular(1000,1,1,.3,300)['roi_pct'],0)

    def test_parametros_invalidos(self):
        for inputs in [(-1,.5,.4,.3,20),(1000,1.1,.4,.3,20),(1000,.5,-1,.3,20),
                       (1000,.5,.4,.3,-1),(np.nan,.5,.4,.3,20)]:
            with self.assertRaises(ValueError):simular(*inputs)

    def test_cuadrantes_y_ausencia_de_evidencia(self):
        table=pd.DataFrame({'resenas':[10,10,1,1,0],'exposicion':[100,1,100,1,0]})
        self.assertEqual(priorizar(table,5,50).prioridad.tolist(),
            ['Intervención inmediata','Monitoreo activo','Monitoreo activo','Baja prioridad','Sin observaciones'])
        self.assertEqual(priorizar(table,0,0).iloc[-1].prioridad,'Sin observaciones')

    def test_recurrencia_y_montos_sin_doble_conteo(self):
        df=pd.DataFrame({'id_orden':[1,2,3,4], 'id_cliente':['a','a','b','b'],
            'fecha_orden':['2026-01-01']*4,'comentario':['expect range']*4,
            'calificacion':[1,2,5,1],'total_orden':[100.,200.,400.,-50.],
            'tuvo_recompra':[1,0,0,0],'categoria_principal':['Hogar','Hogar','Ropa','Ropa'],
            'entrega_negativa':[0,0,0,1],'ciudad_cliente':['A']*4,'precio_base_promedio':[10.]*4})
        prepared=preparar_datos(df,self.artifact)
        summary=resumir_categorias(prepared).set_index('categoria')
        self.assertEqual(summary.loc['Hogar','ordenes_insatisfaccion_recurrente'],2)
        self.assertEqual(summary.loc['Ropa','ordenes_insatisfaccion_recurrente'],0)
        self.assertEqual(summary.exposicion.sum(),600)
        self.assertEqual(resumir_topicos(prepared,self.artifact).resenas.sum(),4)
        self.assertTrue(resumir_categorias(prepared.iloc[:0]).empty)
        with self.assertRaises(ValueError):preparar_datos(pd.concat([df,df.iloc[:1]]),self.artifact)

    def test_exportacion_no_interpreta_formulas(self):
        content=csv_ejecutivo(pd.DataFrame({'Tópico':['=HYPERLINK("bad")','normal']})).decode('utf-8-sig')
        self.assertIn("'=HYPERLINK",content)


if __name__=='__main__':unittest.main()
