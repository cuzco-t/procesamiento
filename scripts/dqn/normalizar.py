#!/usr/bin/env python3
"""
Normalización de vectores en staging_resultados3.
Uso: python normalizar.py --scaler minmax [--batch-size 1000]
"""

import json
import os
import argparse
import psycopg2
import psycopg2.extras
from typing import List, Optional, Tuple

# ============================================================
# Configuración de conexión (usa variables de entorno o valores por defecto)
# ============================================================
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", 5432)),
    "dbname": os.getenv("DB_NAME", "meta_automl"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", "123456"),
}

# Valores bandera que deben conservarse sin normalizar
FLAG_VALUES = {-1111.0, 2222.0}
# Número de dimensiones del vector (según DDL)
VECTOR_DIM = 280


def parse_vector(text: Optional[str]) -> Optional[List[float]]:
    """Convierte una cadena de vector pgvector en una lista de floats."""
    if text is None:
        return None
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    elif text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    parts = text.split(",")
    return [float(x.strip()) for x in parts if x.strip() != ""]


def vector_to_string(vec: List[float]) -> str:
    """Convierte lista de floats a representación de cadena para pgvector."""
    return "[" + ",".join(str(v) for v in vec) + "]"


def is_flag(val: float) -> bool:
    return val in FLAG_VALUES


# ============================================================
# Clases de normalización (estrategia intercambiable)
# ============================================================
class Scaler:
    """Clase base para normalizadores de vectores con manejo de banderas."""
    def __init__(self, dims: int):
        self.dims = dims

    def init_fit(self):
        """Inicializa estructuras para la recolección de estadísticas."""
        pass

    def update_dim(self, dim: int, val: float):
        """Acumula un valor no bandera para una dimensión dada."""
        raise NotImplementedError

    def finalize_fit(self):
        """Calcula las estadísticas finales después de recorrer todos los datos."""
        pass

    def transform(self, dim: int, val: float) -> float:
        """Transforma un valor. Si es bandera, se devuelve sin cambios."""
        if is_flag(val):
            return val
        raise NotImplementedError


class MinMaxScaler(Scaler):
    def init_fit(self):
        self.mins = [float("inf")] * self.dims
        self.maxs = [float("-inf")] * self.dims

    def update_dim(self, dim, val):
        if val < self.mins[dim]:
            self.mins[dim] = val
        if val > self.maxs[dim]:
            self.maxs[dim] = val

    def finalize_fit(self):
        # Para dimensiones sin datos (poco probable) asignamos un rango neutro
        for i in range(self.dims):
            if self.mins[i] > self.maxs[i]:
                self.mins[i] = 0.0
                self.maxs[i] = 1.0

    def transform(self, dim, val):
        if is_flag(val):
            return val
        rng = self.maxs[dim] - self.mins[dim]
        if rng == 0:
            return 0.0
        return (val - self.mins[dim]) / rng


class StandardScaler(Scaler):
    """Z-score usando algoritmo de Welford (online)."""
    def init_fit(self):
        self.counts = [0] * self.dims
        self.means = [0.0] * self.dims
        self.M2 = [0.0] * self.dims

    def update_dim(self, dim, val):
        count = self.counts[dim] + 1
        delta = val - self.means[dim]
        self.means[dim] += delta / count
        delta2 = val - self.means[dim]
        self.M2[dim] += delta * delta2
        self.counts[dim] = count

    def finalize_fit(self):
        self.stds = [0.0] * self.dims
        for i in range(self.dims):
            if self.counts[i] > 1:
                self.stds[i] = (self.M2[i] / (self.counts[i] - 1)) ** 0.5
            else:
                self.stds[i] = 1.0  # para evitar división por cero si no hay variabilidad

    def transform(self, dim, val):
        if is_flag(val):
            return val
        if self.stds[dim] == 0:
            return 0.0
        return (val - self.means[dim]) / self.stds[dim]


class RobustScaler(Scaler):
    """Escalado robusto basado en mediana e IQR. Requiere almacenar todos los valores."""
    def init_fit(self):
        self.values = [[] for _ in range(self.dims)]

    def update_dim(self, dim, val):
        self.values[dim].append(val)

    def finalize_fit(self):
        self.medians = [0.0] * self.dims
        self.iqrs = [1.0] * self.dims
        for i in range(self.dims):
            vals = sorted(self.values[i])
            n = len(vals)
            if n == 0:
                self.medians[i] = 0.0
                self.iqrs[i] = 1.0
            else:
                # mediana
                if n % 2 == 1:
                    self.medians[i] = vals[n // 2]
                else:
                    self.medians[i] = (vals[n // 2 - 1] + vals[n // 2]) / 2.0
                # IQR = Q3 - Q1
                def percentile(sorted_vals, perc):
                    if not sorted_vals:
                        return 0.0
                    k = (perc / 100.0) * (len(sorted_vals) - 1)
                    f = int(k)
                    c = k - f
                    if f + 1 < len(sorted_vals):
                        return sorted_vals[f] + c * (sorted_vals[f + 1] - sorted_vals[f])
                    else:
                        return sorted_vals[f]

                q1 = percentile(vals, 25)
                q3 = percentile(vals, 75)
                iqr = q3 - q1
                if iqr == 0:
                    iqr = 1.0
                self.iqrs[i] = iqr
        # Liberar valores almacenados para ahorrar memoria
        self.values = None

    def transform(self, dim, val):
        if is_flag(val):
            return val
        return (val - self.medians[dim]) / self.iqrs[dim]


def create_scaler(name: str, dims: int) -> Scaler:
    if name == "minmax":
        return MinMaxScaler(dims)
    elif name == "standard":
        return StandardScaler(dims)
    elif name == "robust":
        return RobustScaler(dims)
    else:
        raise ValueError(f"Escalador desconocido: {name}")


# ============================================================
# Función principal
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Normaliza vectores de staging_resultados3.")
    parser.add_argument(
        "--scaler",
        default="minmax",
        choices=["minmax", "standard", "robust"],
        help="Algoritmo de normalización (default: minmax).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Tamaño del lote para inserción (default: 1000).",
    )
    args = parser.parse_args()

    print(f"Usando escalador: {args.scaler}")
    # 1. Conectar a la base de datos
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = False  # usaremos transacciones manuales

    try:
        # 2. Ajuste (fit) de los normalizadores
        print("Recolectando estadísticas para normalización...")
        scaler_ea = create_scaler(args.scaler, VECTOR_DIM)
        scaler_es = create_scaler(args.scaler, VECTOR_DIM)
        scaler_ea.init_fit()
        scaler_es.init_fit()

        # Usamos un cursor del lado del servidor para no cargar todo en RAM
        with conn.cursor(name="fit_cursor") as cur_fit:
            cur_fit.itersize = 1000
            cur_fit.execute("SELECT estado_actual, estado_siguiente FROM staging_resultados3")
            for row in cur_fit:
                ea_text, es_text = row[0], row[1]
                # estado_actual (siempre presente según el enunciado)
                vec_ea = parse_vector(ea_text)
                if vec_ea:
                    for i, val in enumerate(vec_ea):
                        if not is_flag(val):
                            scaler_ea.update_dim(i, val)
                # estado_siguiente (puede ser NULL)
                if es_text is not None:
                    vec_es = parse_vector(es_text)
                    if vec_es:
                        for i, val in enumerate(vec_es):
                            if not is_flag(val):
                                scaler_es.update_dim(i, val)

        scaler_ea.finalize_fit()
        scaler_es.finalize_fit()
        print("Estadísticas calculadas.")

        # 3. Preparar la nueva tabla pipelines_normalizados
        with conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS pipelines_normalizados")
            # Copia la estructura exacta de staging_resultados3 (incluye índices, constraints)
            cur.execute(
                "CREATE TABLE pipelines_normalizados (LIKE staging_resultados3 INCLUDING ALL)"
            )
            # Eliminar la generación automática del id para insertar los valores originales
            cur.execute("ALTER TABLE pipelines_normalizados ALTER COLUMN id_ejecucion DROP IDENTITY")
        conn.commit()
        print("Tabla pipelines_normalizados creada.")

        # 4. Leer datos originales, transformar e insertar por lotes
        # Obtenemos los nombres de columnas en el orden correcto
        with conn.cursor() as cur_cols:
            cur_cols.execute("SELECT * FROM staging_resultados3 LIMIT 0")
            columns = [desc[0] for desc in cur_cols.description]

        # Índices de las columnas vectoriales
        idx_ea = columns.index("estado_actual")
        idx_es = columns.index("estado_siguiente")

        # Preparar sentencia INSERT
        placeholders = ", ".join(["%s"] * len(columns))
        insert_sql = (
            f"INSERT INTO pipelines_normalizados ({', '.join(columns)}) "
            f"VALUES ({placeholders})"
        )

        # Lectura de datos de origen con cursor del lado del servidor
        with conn.cursor() as cur_read:
            # Sin nombre -> es cursor client-side
            cur_read.execute("SELECT * FROM staging_resultados3")
            batch = []
            total = 0
            while True:
                rows = cur_read.fetchmany(args.batch_size)
                if not rows:
                    break
                for row in rows:
                    row_list = list(row)

                    # Convertir dict/list a JSON string (evita error "can't adapt type 'dict'")
                    for i, value in enumerate(row_list):
                        if isinstance(value, (dict, list)):
                            row_list[i] = json.dumps(value)

                    # Transformar estado_actual
                    if row_list[idx_ea] is not None:
                        vec_ea = parse_vector(row_list[idx_ea])
                        if vec_ea:
                            transformed_ea = [
                                scaler_ea.transform(i, v) for i, v in enumerate(vec_ea)
                            ]
                            row_list[idx_ea] = vector_to_string(transformed_ea)

                    # Transformar estado_siguiente (respetar NULL)
                    if row_list[idx_es] is not None:
                        vec_es = parse_vector(row_list[idx_es])
                        if vec_es:
                            transformed_es = [
                                scaler_es.transform(i, v) for i, v in enumerate(vec_es)
                            ]
                            row_list[idx_es] = vector_to_string(transformed_es)

                    batch.append(tuple(row_list))

                    if len(batch) >= args.batch_size:
                        with conn.cursor() as cur_ins:
                            cur_ins.executemany(insert_sql, batch)
                        conn.commit()
                        total += len(batch)
                        print(f"Insertadas {total} filas...")
                        batch = []

                # Insertar lote restante si el bucle termina justo
                if batch:
                    with conn.cursor() as cur_ins:
                        cur_ins.executemany(insert_sql, batch)
                    conn.commit()
                    total += len(batch)
                    batch = []

        print("Normalización completada exitosamente.")

    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()


if __name__ == "__main__":
    main()