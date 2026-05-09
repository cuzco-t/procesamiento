import psycopg2
from pgvector.psycopg2 import register_vector

def get_connection(db_config):
    """Establece conexión a PostgreSQL y registra el tipo vector."""
    conn = psycopg2.connect(**db_config)
    register_vector(conn)
    return conn

def fetch_vector_data(conn):
    """
    Ejecuta la consulta y devuelve una lista de diccionarios con los datos.
    Cada diccionario contiene:
        id_ejecucion, tipo_tarea, nombre_dataset, estado_actual (list[float])
    """
    query = """
    SELECT 
        id_ejecucion,
        tipo_tarea,
        nombre_dataset,
        estado_actual
    FROM (
        SELECT
            sr.id_ejecucion,
            sr.tipo_tarea,
            sr.nombre_dataset,
            ROW_NUMBER() OVER (
                PARTITION BY sr.tipo_tarea, sr.nombre_dataset
                ORDER BY sr.num_pipeline ASC, sr.paso_t ASC
            ) AS rn,
            sr.estado_actual
        FROM staging_resultados3 sr
    ) AS t
    WHERE rn = 1
    """
    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
    
    data = []
    for row in rows:
        data.append({
            'id_ejecucion': row[0],
            'tipo_tarea': row[1],
            'nombre_dataset': row[2],
            'estado_actual': row[3]  # Esto ya es una lista de floats gracias a pgvector
        })
    return data