"""
Módulo base de conexión y pipeline de agregación en MongoDB Atlas
para el Grupo 6: Priorización de Mejoras de Producto y Servicio Postventa (Voz del Cliente).

Base de datos: ecommerce_taller (colecciones: ordenes, productos, clientes)
"""

from __future__ import annotations

import certifi
import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
from pymongo import MongoClient

load_dotenv(Path(__file__).with_name(".env"))
MONGO_URI = os.environ.get("MONGODB_URI", "")
DB_NAME = "ecommerce_taller"


def get_mongo_client(uri: str = MONGO_URI, timeout_ms: int = 8000) -> MongoClient:
    """Crea y retorna un cliente de MongoDB Atlas con TLS verificado vía certifi."""
    if not uri:
        raise ValueError("Configura MONGODB_URI en .env o en los secrets de Streamlit.")
    return MongoClient(uri, serverSelectionTimeoutMS=timeout_ms, tlsCAFile=certifi.where(), retryWrites=False)


def construir_pipeline_voc() -> list[dict]:
    """
    Construye el pipeline del Aggregation Framework en MongoDB Atlas:
    1. Filtra órdenes con reseña no nula y comentario no vacío ($match).
    2. Cruza con clientes ($lookup) manejando ciudad: null -> 'Sin Ciudad'.
    3. Calcula comportamiento posterior del cliente (total de órdenes, órdenes posteriores,
       tasa de recompra y gasto histórico) mediante $lookup sobre ordenes del mismo cliente.
    4. Desagrega items ($unwind) y cruza con productos ($lookup) limpiando precio_base
       (ej. '$47.38' -> double con $replaceOne + $toDouble).
    5. Marca anomalías de entrega (tiempo_entrega_dias < 0) para auditoría explícita.
    """
    return [
        # 1. Filtrar órdenes con reseña válida
        {
            "$match": {
                "resena": {"$ne": None},
                "resena.comentario": {"$exists": True, "$ne": None, "$ne": ""},
            }
        },
        # 2. Cruce con clientes
        {
            "$lookup": {
                "from": "clientes",
                "localField": "id_cliente",
                "foreignField": "_id",
                "as": "cliente_info",
            }
        },
        {"$unwind": {"path": "$cliente_info", "preserveNullAndEmptyArrays": True}},
        # 3. Comportamiento posterior del cliente (órdenes del mismo cliente)
        {
            "$lookup": {
                "from": "ordenes",
                "let": {"cid": "$id_cliente", "f_actual": "$fecha_orden"},
                "pipeline": [
                    {"$match": {"$expr": {"$eq": ["$id_cliente", "$$cid"]}}},
                    {
                        "$group": {
                            "_id": None,
                            "total_ordenes_cliente": {"$sum": 1},
                            "ordenes_posteriores": {
                                "$sum": {
                                    "$cond": [{"$gt": ["$fecha_orden", "$$f_actual"]}, 1, 0]
                                }
                            },
                            "ordenes_canceladas_cliente": {
                                "$sum": {
                                    "$cond": [{"$eq": ["$estado", "Cancelada"]}, 1, 0]
                                }
                            },
                        }
                    },
                ],
                "as": "hist_cliente",
            }
        },
        {"$unwind": {"path": "$hist_cliente", "preserveNullAndEmptyArrays": True}},
        # 4. Desagregar ítems de la orden y cruzar con productos
        {"$unwind": {"path": "$items", "preserveNullAndEmptyArrays": False}},
        {
            "$lookup": {
                "from": "productos",
                "localField": "items.id_producto",
                "foreignField": "_id",
                "as": "prod_info",
            }
        },
        {"$unwind": {"path": "$prod_info", "preserveNullAndEmptyArrays": True}},
        # 5. Proyección limpia y manejo explícito de datos sucios en el servidor
        {
            "$project": {
                "_id": 0,
                "id_orden": "$_id",
                "id_cliente": 1,
                "fecha_orden": 1,
                "canal_venta": {"$ifNull": ["$canal_venta", "Desconocido"]},
                "metodo_pago": {"$ifNull": ["$metodo_pago", "Desconocido"]},
                "estado": {"$ifNull": ["$estado", "Desconocido"]},
                "total_orden": {"$toDouble": {"$ifNull": ["$total_orden", 0]}},
                "tiempo_entrega_dias_raw": "$tiempo_entrega_dias",
                "entrega_negativa": {
                    "$cond": [{"$lt": ["$tiempo_entrega_dias", 0]}, 1, 0]
                },
                "tiempo_entrega_dias_limpio": {
                    "$cond": [
                        {"$lt": ["$tiempo_entrega_dias", 0]},
                        None,
                        "$tiempo_entrega_dias",
                    ]
                },
                "calificacion": "$resena.calificacion",
                "comentario": "$resena.comentario",
                "ciudad_cliente": {"$ifNull": ["$cliente_info.ciudad", "Sin Ciudad"]},
                "segmento_cliente": {"$ifNull": ["$cliente_info.segmento", "Sin Segmento"]},
                "pais_cliente": {"$ifNull": ["$cliente_info.direccion.pais", "Desconocido"]},
                "id_producto": "$items.id_producto",
                "cantidad_item": "$items.cantidad",
                "precio_unit_item": "$items.precio_unit",
                "sku": "$prod_info.sku",
                "nombre_producto": "$prod_info.nombre",
                "categoria": {"$ifNull": ["$prod_info.categoria", "Sin Categoría"]},
                "marca": {"$ifNull": ["$prod_info.marca", "Sin Marca"]},
                # Limpieza de precio_base (ej. "$47.38" -> 47.38)
                "precio_base_limpio": {
                    "$convert": {
                        "input": {
                            "$cond": [
                                {"$eq": [{"$type": "$prod_info.precio_base"}, "string"]},
                                {
                                    "$replaceOne": {
                                        "input": "$prod_info.precio_base",
                                        "find": {"$literal": "$"},
                                        "replacement": "",
                                    }
                                },
                                "$prod_info.precio_base",
                            ]
                        },
                        "to": "double",
                        "onError": None,
                        "onNull": None,
                    }
                },
                "total_ordenes_cliente": {"$ifNull": ["$hist_cliente.total_ordenes_cliente", 1]},
                "ordenes_posteriores": {"$ifNull": ["$hist_cliente.ordenes_posteriores", 0]},
                "tuvo_recompra": {
                    "$cond": [
                        {"$gt": [{"$ifNull": ["$hist_cliente.ordenes_posteriores", 0]}, 0]},
                        1,
                        0,
                    ]
                },
            }
        },
        # 6. Agrupar a nivel de orden para evitar duplicar reseñas al modelar NLP,
        #    conservando la categoría principal (mayor valor) y lista de categorías
        {
            "$group": {
                "_id": "$id_orden",
                "id_cliente": {"$first": "$id_cliente"},
                "fecha_orden": {"$first": "$fecha_orden"},
                "canal_venta": {"$first": "$canal_venta"},
                "metodo_pago": {"$first": "$metodo_pago"},
                "estado": {"$first": "$estado"},
                "total_orden": {"$first": "$total_orden"},
                "tiempo_entrega_dias_raw": {"$first": "$tiempo_entrega_dias_raw"},
                "entrega_negativa": {"$first": "$entrega_negativa"},
                "tiempo_entrega_dias_limpio": {"$first": "$tiempo_entrega_dias_limpio"},
                "calificacion": {"$first": "$calificacion"},
                "comentario": {"$first": "$comentario"},
                "ciudad_cliente": {"$first": "$ciudad_cliente"},
                "segmento_cliente": {"$first": "$segmento_cliente"},
                "pais_cliente": {"$first": "$pais_cliente"},
                "categorias": {"$addToSet": "$categoria"},
                "categoria_principal": {"$first": "$categoria"},
                "precio_base_promedio": {"$avg": "$precio_base_limpio"},
                "cantidad_total_items": {"$sum": "$cantidad_item"},
                "total_ordenes_cliente": {"$first": "$total_ordenes_cliente"},
                "ordenes_posteriores": {"$first": "$ordenes_posteriores"},
                "tuvo_recompra": {"$first": "$tuvo_recompra"},
            }
        },
        {"$sort": {"_id": 1}},
    ]


def cargar_dataset_voc(uri: str = MONGO_URI, db_name: str = DB_NAME) -> pd.DataFrame:
    """Ejecuta el pipeline de agregación en MongoDB Atlas y retorna un DataFrame."""
    client = get_mongo_client(uri=uri)
    try:
        db = client[db_name]
        registros = list(db["ordenes"].aggregate(construir_pipeline_voc()))
    finally:
        client.close()

    if not registros:
        return pd.DataFrame()

    df = pd.DataFrame(registros).rename(columns={"_id": "id_orden"})
    return df


if __name__ == "__main__":
    df_voc = cargar_dataset_voc()
    print(f"Registros VoC extraídos: {len(df_voc)}")
    print("Columnas:", list(df_voc.columns))
    print("\nDistribución por calificación:")
    print(df_voc["calificacion"].value_counts().sort_index())
    print("\nEntregas negativas detectadas:", int(df_voc["entrega_negativa"].sum()))
    print("Clientes 'Sin Ciudad':", int((df_voc["ciudad_cliente"] == "Sin Ciudad").sum()))
    print("Categorías principales:", df_voc["categoria_principal"].value_counts().to_dict())
