import csv
import os
from db_connector import get_connection, fetch_vector_data
from normalizers import get_normalizer

# Configuración de la base de datos (ajústala a tu entorno)
DB_CONFIG = {
    'dbname': 'meta_automl',
    'user': 'postgres',
    'password': '123456',
    'host': 'localhost',
    'port': 5432
}

# Parámetros de normalización
TARGET_DIMENSIONS = 185
NORMALIZATION_TYPE = 'minmax'  # Cambia a 'robust' o 'zscore' para otros escaladores
OUTPUT_DATA_CSV = 'data/normalized_data.csv'
OUTPUT_PARAMS_CSV = 'data/normalization_params.csv'

def main():
    # 1. Conectar y obtener datos
    print("Conectando a PostgreSQL...")
    conn = get_connection(DB_CONFIG)
    raw_data = fetch_vector_data(conn)
    conn.close()
    print(f"Registros obtenidos: {len(raw_data)}")

    # 2. Extraer los vectores y recortar a las primeras TARGET_DIMENSIONS dimensiones
    vectors = []
    metadata = []
    for row in raw_data:
        full_vector = row['estado_actual']
        if len(full_vector) < TARGET_DIMENSIONS:
            raise ValueError(f"El vector tiene {len(full_vector)} dimensiones, se esperaban al menos {TARGET_DIMENSIONS}")
        truncated = full_vector[:TARGET_DIMENSIONS]
        vectors.append(truncated)
        metadata.append({
            'id_ejecucion': row['id_ejecucion'],
            'tipo_tarea': row['tipo_tarea'],
            'nombre_dataset': row['nombre_dataset']
        })

    # 3. Normalizar
    print(f"Normalizando con {NORMALIZATION_TYPE}...")
    normalizer = get_normalizer(NORMALIZATION_TYPE)
    normalized_vectors = normalizer.fit_transform(vectors)

    # 4. Guardar datos normalizados en CSV
    print(f"Guardando datos en {OUTPUT_DATA_CSV}...")
    # Definir las columnas: metadatos + dim_0, dim_1, ..., dim_184
    fieldnames = ['id_ejecucion', 'tipo_tarea', 'nombre_dataset'] + \
                 [f'dim_{i}' for i in range(TARGET_DIMENSIONS)]
    with open(OUTPUT_DATA_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for meta, vec in zip(metadata, normalized_vectors):
            row = {**meta}
            for i, val in enumerate(vec):
                row[f'dim_{i}'] = val
            writer.writerow(row)

    # 5. Guardar parámetros de normalización (para desnormalizar después)
    print(f"Guardando parámetros en {OUTPUT_PARAMS_CSV}...")
    params = normalizer.get_params()
    # params es un dict de dicts, p.ej. {'min': {0:..., 1:...}, 'max': {...}}
    # Convertimos a lista de diccionarios planos
    param_names = sorted(params.keys())  # min, max para minmax; median, iqr para robust; mean, std para z
    fieldnames_params = ['dimension'] + param_names
    with open(OUTPUT_PARAMS_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_params)
        writer.writeheader()
        for dim in range(TARGET_DIMENSIONS):
            row = {'dimension': dim}
            for pname in param_names:
                row[pname] = params[pname][dim]
            writer.writerow(row)

    print("Proceso completado exitosamente.")

if __name__ == '__main__':
    main()