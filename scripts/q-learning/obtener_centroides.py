#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script para obtener centroides usando K-Means con k=10.
Lee un CSV normalizado y extrae los centroides del clustering.

Autor: Experto en ML
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

# ============================
# CONFIGURACIÓN
# ============================
FILE_PATH = "data/normalized_data.csv"          # Ruta del archivo de datos
SKIP_FIRST_COLS = 3                              # Saltar las primeras 3 columnas
SKIP_LAST_COLS = 0                               # Saltar las últimas columnas (0 si no aplica)
N_CLUSTERS = 10                                  # Número de clusters (k)
RANDOM_STATE = 42
OUTPUT_FILE = "data/centroides_k10.csv"         # Archivo de salida para los centroides

# ============================
# 1. CARGA Y PREPARACIÓN DE DATOS
# ============================
print("=" * 60)
print("OBTENCIÓN DE CENTROIDES CON K-MEANS (k=10)")
print("=" * 60)
print(f"\n✓ Leyendo datos desde: {FILE_PATH}")

try:
    df = pd.read_csv(FILE_PATH)
    print(f"  → Datos cargados: {df.shape[0]} muestras, {df.shape[1]} columnas")
except FileNotFoundError:
    print(f"✗ Error: No se encontró el archivo {FILE_PATH}")
    exit(1)

# Descartar columnas según configuración
cols_to_drop = []
if SKIP_FIRST_COLS > 0:
    cols_to_drop.extend(df.columns[:SKIP_FIRST_COLS])
if SKIP_LAST_COLS > 0:
    cols_to_drop.extend(df.columns[-SKIP_LAST_COLS:])

df_features = df.drop(columns=cols_to_drop, errors='ignore')
feature_names = df_features.columns.tolist()

# Convertir a valores numéricos
X = df_features.values.astype(np.float64)
print(f"  → Características utilizadas: {X.shape[1]}")
print(f"  → Características: {', '.join(feature_names)}")

# ============================
# 2. APLICAR K-MEANS
# ============================
print(f"\n✓ Aplicando K-Means con k={N_CLUSTERS}...")
kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=RANDOM_STATE,
    n_init=10,
    max_iter=300
)

# Ajustar el modelo y obtener etiquetas
labels = kmeans.fit_predict(X)
centroides = kmeans.cluster_centers_

print(f"  → Modelo entrenado")
print(f"  → Inercia: {kmeans.inertia_:.4f}")
print(f"  → Centroides obtenidos: {centroides.shape}")

# ============================
# 3. MOSTRAR ESTADÍSTICAS
# ============================
print(f"\n✓ ESTADÍSTICAS DE CLUSTERING:")
print(f"  → Número total de muestras: {X.shape[0]}")
print(f"  → Número de características: {X.shape[1]}")
print(f"  → Número de clusters: {N_CLUSTERS}")
print(f"  → Shape de centroides: {centroides.shape}")

print(f"\n✓ DISTRIBUCIÓN DE MUESTRAS POR CLUSTER:")
unique, counts = np.unique(labels, return_counts=True)
for cluster_id, count in zip(unique, counts):
    percentage = (count / X.shape[0]) * 100
    print(f"  → Cluster {cluster_id}: {count} muestras ({percentage:.2f}%)")

# ============================
# 4. GUARDAR CENTROIDES
# ============================
print(f"\n✓ Guardando centroides...")

# Crear DataFrame con centroides
centroides_df = pd.DataFrame(
    centroides,
    columns=feature_names
)

# Agregar índice de cluster
centroides_df.insert(0, 'cluster_id', range(N_CLUSTERS))

# Guardar a CSV
centroides_df.to_csv(OUTPUT_FILE, index=False)
print(f"  → Centroides guardados en: {OUTPUT_FILE}")
print(f"  → Shape del archivo: {centroides_df.shape}")

# ============================
# 5. MOSTRAR RESUMEN DE CENTROIDES
# ============================
print(f"\n✓ RESUMEN DE CENTROIDES (primeras 5 características):")
print(f"\n{centroides_df.iloc[:, :min(6, len(feature_names)+1)].to_string()}")

# ============================
# 6. INFORMACIÓN ADICIONAL
# ============================
print(f"\n✓ INFORMACIÓN DE CENTROIDES:")
print(f"  → Centroide mínimo (en cada dimensión):")
print(f"     {np.min(centroides, axis=0)}")
print(f"  → Centroide máximo (en cada dimensión):")
print(f"     {np.max(centroides, axis=0)}")
print(f"  → Centroide promedio (media de todos):")
print(f"     {np.mean(centroides, axis=0)}")

print(f"\n{'=' * 60}")
print(f"✓ PROCESO COMPLETADO EXITOSAMENTE")
print(f"{'=' * 60}\n")
