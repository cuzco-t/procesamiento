import psycopg2
import random
from collections import defaultdict

# ------------------------------------------------------------
# Configuración de conexión (ajusta si es necesario)
# ------------------------------------------------------------
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "meta_automl",
    "user": "postgres",
    "password": "123456"
}

# ------------------------------------------------------------
# Consulta SQL (exactamente la que proporcionaste)
# ------------------------------------------------------------
SQL = """
SELECT 
    *
FROM (
    SELECT 
        *,
        CASE
            WHEN max_recompensa = 0 THEN 'dataset_imposible'
            -- TAREAS DE CLASIFICACION
            WHEN tipo_tarea = 'clasificacion'
                AND max_recompensa > 0 AND max_recompensa <= (
                    SELECT percentile_cont(0.33) WITHIN GROUP (ORDER BY recompensa)
                    FROM pipelines_recompensa 
                    WHERE tipo_tarea = 'clasificacion'
                        AND recompensa > 0
                ) THEN 'dataset_dificultad_alta'
            WHEN tipo_tarea = 'clasificacion'
                AND max_recompensa 
                    > (
                        SELECT percentile_cont(0.33) WITHIN GROUP (ORDER BY recompensa)
                        FROM pipelines_recompensa 
                        WHERE tipo_tarea = 'clasificacion'
                            AND recompensa > 0
                    ) 
                    AND max_recompensa <= (
                        SELECT percentile_cont(0.66) WITHIN GROUP (ORDER BY recompensa)
                        FROM pipelines_recompensa 
                        WHERE tipo_tarea = 'clasificacion'
                            AND recompensa > 0
                    )
                THEN 'dataset_dificultad_media'
            WHEN tipo_tarea = 'clasificacion'
                AND max_recompensa 
                    > (
                        SELECT percentile_cont(0.66) WITHIN GROUP (ORDER BY recompensa)
                        FROM pipelines_recompensa 
                        WHERE tipo_tarea = 'clasificacion'
                            AND recompensa > 0
                    ) 
                THEN 'dataset_dificultad_baja'
            -- TAREAS DE REGRESION
            WHEN tipo_tarea = 'regresion'
                AND max_recompensa > 0 AND max_recompensa <= (
                    SELECT percentile_cont(0.33) WITHIN GROUP (ORDER BY recompensa)
                    FROM pipelines_recompensa 
                    WHERE tipo_tarea = 'regresion'
                        AND recompensa > 0
                ) THEN 'dataset_dificultad_alta'
            WHEN tipo_tarea = 'regresion'
                AND max_recompensa 
                    > (
                        SELECT percentile_cont(0.33) WITHIN GROUP (ORDER BY recompensa)
                        FROM pipelines_recompensa 
                        WHERE tipo_tarea = 'regresion'
                            AND recompensa > 0
                    ) 
                    AND max_recompensa <= (
                        SELECT percentile_cont(0.66) WITHIN GROUP (ORDER BY recompensa)
                        FROM pipelines_recompensa 
                        WHERE tipo_tarea = 'regresion'
                            AND recompensa > 0
                    )
                THEN 'dataset_dificultad_media'
            WHEN tipo_tarea = 'regresion'
                AND max_recompensa 
                    > (
                        SELECT percentile_cont(0.66) WITHIN GROUP (ORDER BY recompensa)
                        FROM pipelines_recompensa 
                        WHERE tipo_tarea = 'regresion'
                            AND recompensa > 0
                    ) 
                THEN 'dataset_dificultad_baja'
            -- TAREAS CLUSTERING
            WHEN tipo_tarea = 'clustering'
                AND max_recompensa > 0 AND max_recompensa <= (
                    SELECT percentile_cont(0.33) WITHIN GROUP (ORDER BY recompensa)
                    FROM pipelines_recompensa 
                    WHERE tipo_tarea = 'clustering'
                        AND recompensa > 0
                ) THEN 'dataset_dificultad_alta'
            WHEN tipo_tarea = 'clustering'
                AND max_recompensa 
                    > (
                        SELECT percentile_cont(0.33) WITHIN GROUP (ORDER BY recompensa)
                        FROM pipelines_recompensa 
                        WHERE tipo_tarea = 'clustering'
                            AND recompensa > 0
                    ) 
                    AND max_recompensa <= (
                        SELECT percentile_cont(0.66) WITHIN GROUP (ORDER BY recompensa)
                        FROM pipelines_recompensa 
                        WHERE tipo_tarea = 'clustering'
                            AND recompensa > 0
                    )
                THEN 'dataset_dificultad_media'
            WHEN tipo_tarea = 'clustering'
                AND max_recompensa 
                    > (
                        SELECT percentile_cont(0.66) WITHIN GROUP (ORDER BY recompensa)
                        FROM pipelines_recompensa 
                        WHERE tipo_tarea = 'clustering'
                            AND recompensa > 0
                    ) 
                THEN 'dataset_dificultad_baja'
            ELSE 'NA'
        END AS estrato
    FROM (
        SELECT 
            pr.tipo_tarea , 
            pr.nombre_dataset ,
            MAX(pr.recompensa ) AS max_recompensa
        FROM pipelines_recompensa pr 
        GROUP BY 
            pr.tipo_tarea , 
            pr.nombre_dataset 
    )       
) AS t
"""

# ------------------------------------------------------------
# Distribución deseada por fold (según tu especificación)
# ------------------------------------------------------------
DISTRIBUCION = {
    "fold1": {
        "clasificacion": {
            "dataset_imposible": 18,
            "dataset_dificultad_alta": 1,
            "dataset_dificultad_media": 4,
            "dataset_dificultad_baja": 10
        },
        "regresion": {
            "dataset_imposible": 14,
            "dataset_dificultad_alta": 2,
            "dataset_dificultad_media": 4,
            "dataset_dificultad_baja": 11
        },
        "clustering": {
            "dataset_imposible": 22,
            "dataset_dificultad_alta": 1,
            "dataset_dificultad_media": 2,
            "dataset_dificultad_baja": 9
        }
    },
    "fold2": {
        "clasificacion": {
            "dataset_imposible": 18,
            "dataset_dificultad_alta": 1,
            "dataset_dificultad_media": 4,
            "dataset_dificultad_baja": 11
        },
        "regresion": {
            "dataset_imposible": 15,
            "dataset_dificultad_alta": 3,
            "dataset_dificultad_media": 5,
            "dataset_dificultad_baja": 12
        },
        "clustering": {
            "dataset_imposible": 22,
            "dataset_dificultad_alta": 1,
            "dataset_dificultad_media": 2,
            "dataset_dificultad_baja": 9
        }
    },
    "fold3": {
        "clasificacion": {
            "dataset_imposible": 19,
            "dataset_dificultad_alta": 2,
            "dataset_dificultad_media": 4,
            "dataset_dificultad_baja": 11
        },
        "regresion": {
            "dataset_imposible": 15,
            "dataset_dificultad_alta": 3,
            "dataset_dificultad_media": 5,
            "dataset_dificultad_baja": 12
        },
        "clustering": {
            "dataset_imposible": 21,
            "dataset_dificultad_alta": 2,
            "dataset_dificultad_media": 3,
            "dataset_dificultad_baja": 9
        }
    }
}

# ------------------------------------------------------------
# Lógica de construcción de los folds
# ------------------------------------------------------------
def construir_folds(cursor, distribucion, semilla=42):
    """
    1. Ejecuta la consulta y agrupa datasets por (tipo_tarea, estrato).
    2. Baraja cada grupo y lo reparte según la distribución dada.
    3. Retorna un diccionario con la estructura:
         { fold: { tipo_tarea: { estrato: [nombres...] } } }
    """
    cursor.execute(SQL)
    filas = cursor.fetchall()  # cada fila: (tipo_tarea, nombre_dataset, max_recompensa, estrato)

    # Agrupar por (tipo_tarea, estrato)
    grupos = defaultdict(list)
    for tipo, nombre, _, estrato in filas:
        grupos[(tipo, estrato)].append(nombre)

    # Verificar que las cantidades disponibles coincidan con la suma de la distribución
    for tipo in ["clasificacion", "regresion", "clustering"]:
        for estrato in ["dataset_imposible", "dataset_dificultad_alta",
                        "dataset_dificultad_media", "dataset_dificultad_baja"]:
            total_disp = len(grupos[(tipo, estrato)])
            total_pedido = sum(distribucion[f][tipo][estrato]
                               for f in ["fold1", "fold2", "fold3"])
            if total_disp != total_pedido:
                raise ValueError(
                    f"Disponibles {total_disp} datasets para ({tipo},{estrato}), "
                    f"pero la distribución pide {total_pedido}."
                )

    # Fijar semilla para reproducibilidad
    rng = random.Random(semilla)

    # Barajar cada grupo
    for clave in grupos:
        rng.shuffle(grupos[clave])

    # Repartir en los tres folds
    resultado = {
        "fold1": {t: {e: [] for e in [
            "dataset_imposible", "dataset_dificultad_alta",
            "dataset_dificultad_media", "dataset_dificultad_baja"
        ]} for t in ["clasificacion", "regresion", "clustering"]},
        "fold2": {t: {e: [] for e in [
            "dataset_imposible", "dataset_dificultad_alta",
            "dataset_dificultad_media", "dataset_dificultad_baja"
        ]} for t in ["clasificacion", "regresion", "clustering"]},
        "fold3": {t: {e: [] for e in [
            "dataset_imposible", "dataset_dificultad_alta",
            "dataset_dificultad_media", "dataset_dificultad_baja"
        ]} for t in ["clasificacion", "regresion", "clustering"]}
    }

    # Para cada combinación (tipo, estrato), repartimos secuencialmente
    for (tipo, estrato), nombres in grupos.items():
        idx = 0
        for fold in ["fold1", "fold2", "fold3"]:
            n = distribucion[fold][tipo][estrato]
            resultado[fold][tipo][estrato] = nombres[idx:idx + n]
            idx += n

    return resultado


# ------------------------------------------------------------
# Programa principal
# ------------------------------------------------------------
def main():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        with conn.cursor() as cur:
            folds = construir_folds(cur, DISTRIBUCION)
        conn.close()

        # Imprimir resultado en formato legible (o podrías guardarlo como JSON)
        import json
        print(json.dumps(folds, indent=2, ensure_ascii=False))

    except Exception as e:
        print(f"Error: {e}")
        if 'conn' in locals():
            conn.rollback()
            conn.close()


if __name__ == "__main__":
    main()