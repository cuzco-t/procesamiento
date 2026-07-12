#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script de clustering avanzado.
Lee un CSV, omite las primeras 3 columnas (y opcionalmente las últimas 3),
aplica cinco algoritmos y visualiza los resultados con reducción de dimensionalidad
(PCA, t-SNE, UMAP) en 2D y 3D.

Autor: Experto en Python
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # necesario para proyecciones 3D

from sklearn.cluster import (KMeans, DBSCAN, MeanShift, estimate_bandwidth,
                             AgglomerativeClustering)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler  # por si acaso

# UMAP puede que necesite instalación: pip install umap-learn
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("ADVERTENCIA: umap-learn no instalado. Se omitirán los gráficos UMAP.")

# Para la detección del codo en DBSCAN (opcional)
try:
    from kneed import KneeLocator
    KNEED_AVAILABLE = True
except ImportError:
    KNEED_AVAILABLE = False
    print("ADVERTENCIA: kneed no instalado. Se usará una heurística para DBSCAN.")

warnings.filterwarnings('ignore')

# ============================
# CONFIGURACIÓN INICIAL
# ============================
FILE_PATH = "data/normalized_data.csv"          # ← Cambia por la ruta de tu archivo
SKIP_FIRST_COLS = 3              # Saltar las primeras 3 columnas
SKIP_LAST_COLS = 0               # Si quieres saltar también las últimas 3, pon 3
MAX_K = 50                       # Máximo número de clusters a probar en K-means y GMM
RANDOM_STATE = 42

# ============================
# 1. CARGA Y PREPARACIÓN DE DATOS
# ============================
print("Leyendo datos...")
df = pd.read_csv(FILE_PATH)

# Guardar información de tipo_tarea y nombre_dataset (columnas 1 y 2, 0-indexed)
dataset_info = df.iloc[:, [1, 2]].copy() if df.shape[1] > 2 else None
if dataset_info is not None:
    dataset_info.columns = ['tipo_tarea', 'nombre_dataset']
    print(f"Información de datasets capturada: {len(dataset_info)} registros")

# Descartar columnas según configuración
cols_to_drop = []
if SKIP_FIRST_COLS > 0:
    cols_to_drop.extend(df.columns[:SKIP_FIRST_COLS])
if SKIP_LAST_COLS > 0:
    cols_to_drop.extend(df.columns[-SKIP_LAST_COLS:])
df_features = df.drop(columns=cols_to_drop, errors='ignore')

# Asumimos que todas las columnas restantes son numéricas y están normalizadas
X = df_features.values.astype(np.float64)
print(f"Datos cargados: {X.shape[0]} muestras, {X.shape[1]} características.")

# ============================
# 2. FUNCIONES AUXILIARES
# ============================
def guardar_datasets_por_cluster(labels, nombre_algoritmo, dataset_info=None):
    """
    Guarda un CSV con los datasets agrupados por cluster.
    Formato: cluster, tipo_tarea, nombre_dataset
    """
    if dataset_info is None:
        print(f"Advertencia: No hay información de datasets para {nombre_algoritmo}")
        return
    
    # Crear dataframe con cluster y información de dataset
    df_resultado = dataset_info.copy()
    df_resultado['cluster'] = labels
    
    # Reorganizar columnas
    df_resultado = df_resultado[['cluster', 'tipo_tarea', 'nombre_dataset']]
    
    # Guardar archivo
    nombre_archivo = f"data/datasets_por_cluster_{nombre_algoritmo}.csv"
    df_resultado.to_csv(nombre_archivo, index=False)
    print(f"Archivo guardado: {nombre_archivo}")

def encontrar_eps_kneed(X, min_samples):
    """Estima epsilon para DBSCAN usando el gráfico de k-distancias."""
    neigh = NearestNeighbors(n_neighbors=min_samples)
    neigh.fit(X)
    distancias, _ = neigh.kneighbors(X)
    # k-ésima distancia (la última columna porque n_neighbors = min_samples)
    k_dists = np.sort(distancias[:, -1])
    
    if KNEED_AVAILABLE:
        kneedle = KneeLocator(range(len(k_dists)), k_dists, 
                              curve='convex', direction='increasing')
        if kneedle.knee is not None:
            eps = k_dists[kneedle.knee]
        else:
            # fallback
            eps = k_dists[int(0.9 * len(k_dists))]
    else:
        # Heurística simple: punto donde la pendiente supera la media + desviación
        diffs = np.diff(k_dists)
        umbral = np.mean(diffs) + np.std(diffs)
        idx_codo = np.argmax(diffs > umbral)
        eps = k_dists[idx_codo] if idx_codo > 0 else k_dists[-1]
    return eps, k_dists   # k_dists por si quieres dibujarlo luego

def plot_2d3d(X, labels, titulo, noise_label=-1):
    """
    Crea una figura 2x3 con proyecciones PCA, t-SNE y UMAP en 2D (fila superior)
    y 3D (fila inferior), coloreando según la etiqueta de cluster.
    """
    n_clusters = len(set(labels)) - (1 if noise_label in labels else 0)
    print(f"Visualizando {titulo} con {n_clusters} clusters...")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10),
                             subplot_kw=dict(projection=None))
    plt.suptitle(titulo, fontsize=16)

    # Lista de proyecciones a aplicar (nombre, objeto)
    proyecciones = []
    # PCA
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    pca3 = PCA(n_components=3, random_state=RANDOM_STATE)
    proyecciones.append(("PCA 2D", pca2, 0, 0))
    proyecciones.append(("PCA 3D", pca3, 1, 0))
    
    # t-SNE (puede ser lento, usar menos muestras si es muy grande)
    tsne2 = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=30)
    tsne3 = TSNE(n_components=3, random_state=RANDOM_STATE, perplexity=30)
    proyecciones.append(("t-SNE 2D", tsne2, 0, 1))
    proyecciones.append(("t-SNE 3D", tsne3, 1, 1))

    # UMAP (si está disponible)
    if UMAP_AVAILABLE:
        umap2 = umap.UMAP(n_components=2, random_state=RANDOM_STATE)
        umap3 = umap.UMAP(n_components=3, random_state=RANDOM_STATE)
        proyecciones.append(("UMAP 2D", umap2, 0, 2))
        proyecciones.append(("UMAP 3D", umap3, 1, 2))
    else:
        # Rellenamos con texto de que no está disponible
        axes[0, 2].text(0.5, 0.5, 'UMAP no disponible', ha='center')
        axes[0, 2].set_title('UMAP 2D', fontsize=10)
        axes[1, 2].text(0.5, 0.5, 'UMAP no disponible', ha='center')
        axes[1, 2].set_title('UMAP 3D', fontsize=10)

    for nombre, proy, fila, col in proyecciones:
        if X.shape[0] > 2000 and 't-SNE' in nombre:
            # t-SNE muy pesado con muchos puntos; podríamos submuestrear
            pass
        try:
            emb = proy.fit_transform(X)
        except Exception as e:
            print(f"Error al calcular {nombre}: {e}")
            axes[fila, col].text(0.5, 0.5, 'Error', ha='center')
            axes[fila, col].set_title(nombre, fontsize=10)
            continue

        ax = axes[fila, col]
        ax.set_title(nombre, fontsize=10)

        # Separar ruido si procede
        if noise_label in labels:
            mascara_ruido = (labels == noise_label)
            puntos_normales = ~mascara_ruido
            # puntos normales
            if np.any(puntos_normales):
                if emb.shape[1] == 2:
                    ax.scatter(emb[puntos_normales, 0], emb[puntos_normales, 1],
                               c=labels[puntos_normales], cmap='tab10', s=10, alpha=0.7)
                else:
                    ax = fig.add_subplot(2, 3, fila*3+col+1, projection='3d')
                    ax.scatter(emb[puntos_normales, 0], emb[puntos_normales, 1], emb[puntos_normales, 2],
                               c=labels[puntos_normales], cmap='tab10', s=10, alpha=0.7)
            # ruido en negro
            if np.any(mascara_ruido):
                if emb.shape[1] == 2:
                    ax.scatter(emb[mascara_ruido, 0], emb[mascara_ruido, 1],
                               c='black', marker='x', s=20, alpha=0.8, label='Ruido')
                else:
                    ax.scatter(emb[mascara_ruido, 0], emb[mascara_ruido, 1], emb[mascara_ruido, 2],
                               c='black', marker='x', s=20, alpha=0.8, label='Ruido')
                ax.legend()
        else:
            if emb.shape[1] == 2:
                ax.scatter(emb[:, 0], emb[:, 1], c=labels, cmap='tab10', s=10, alpha=0.7)
            else:
                # La proyección 3D ya debería estar creada; reasignamos el eje
                ax = fig.add_subplot(2, 3, fila*3+col+1, projection='3d')
                ax.scatter(emb[:, 0], emb[:, 1], emb[:, 2], c=labels, cmap='tab10', s=10, alpha=0.7)

        if emb.shape[1] == 2:
            ax.set_xlabel('Dim 1')
            ax.set_ylabel('Dim 2')
        else:
            ax.set_xlabel('Dim 1')
            ax.set_ylabel('Dim 2')
            ax.set_zlabel('Dim 3')

    plt.tight_layout()
    plt.show()

# ============================
# 3. ALGORITMOS DE CLUSTERING
# ============================

# --- 3.1 K-means: codo y silueta ---
print("\n--- K-MEANS: análisis de k ---")
inercias = []
siluetas = []
rango_k = range(2, MAX_K+1)

for k in rango_k:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    etiquetas = km.fit_predict(X)
    inercias.append(km.inertia_)
    sil = silhouette_score(X, etiquetas)
    siluetas.append(sil)
    print(f"k={k:2d}  Inercia={km.inertia_:8.2f}  Silueta={sil:.4f}")

# Elegir la k con mayor silueta
k_optimo = np.argmax(siluetas) + 2  # porque rango empezaba en 2
print(f"K óptima por silueta: {k_optimo}")

# Gráficos de codo y silueta
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(rango_k, inercias, marker='o')
ax1.set_title('Método del codo')
ax1.set_xlabel('k')
ax1.set_ylabel('Inercia')
ax1.axvline(k_optimo, color='r', linestyle='--', label=f'k óptima={k_optimo}')
ax1.legend()

ax2.plot(rango_k, siluetas, marker='s', color='orange')
ax2.set_title('Coeficiente de silueta')
ax2.set_xlabel('k')
ax2.set_ylabel('Silueta')
ax2.axvline(k_optimo, color='r', linestyle='--', label=f'k óptima={k_optimo}')
ax2.legend()
plt.tight_layout()
plt.show()

# K-means con k óptima
km_opt = KMeans(n_clusters=k_optimo, random_state=RANDOM_STATE, n_init=10)
labels_kmeans = km_opt.fit_predict(X)

guardar_datasets_por_cluster(labels_kmeans, f"kmeans_k{k_optimo}", dataset_info)
plot_2d3d(X, labels_kmeans, f'K-means (k={k_optimo})')

# --- 3.2 DBSCAN ---
print("\n--- DBSCAN ---")
min_s = min(max(2, int(0.05 * X.shape[0])), X.shape[0] - 1)
# Alternativa: min_s = max(2, min(2 * X.shape[1], X.shape[0] // 4))
print(f"min_samples = {min_s}")

eps, k_dists = encontrar_eps_kneed(X, min_s)
print(f"Epsilon estimado = {eps:.4f}")

db = DBSCAN(eps=eps, min_samples=min_s)
labels_dbscan = db.fit_predict(X)
n_clusters_db = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)
n_ruido = list(labels_dbscan).count(-1)
print(f"Clusters encontrados: {n_clusters_db}, Ruido: {n_ruido} puntos")

guardar_datasets_por_cluster(labels_dbscan, f"dbscan_eps{eps:.4f}", dataset_info)
plot_2d3d(X, labels_dbscan, f'DBSCAN (eps={eps:.3f}, min_s={min_s})', noise_label=-1)

# --- 3.3 Mean-Shift ---
print("\n--- Mean-Shift ---")
# Estimar ancho de banda (sobre una muestra si es muy grande)
cuantil = 0.01
n_muestras_band = min(500, X.shape[0])
bw = estimate_bandwidth(X, quantile=cuantil, n_samples=n_muestras_band)
if bw <= 0:
    bw = np.mean(np.std(X, axis=0))
print(f"Ancho de banda estimado: {bw:.4f}")

ms = MeanShift(bandwidth=bw, bin_seeding=True, n_jobs=-1)
labels_ms = ms.fit_predict(X)
n_clusters_ms = len(np.unique(labels_ms))
print(f"Número de clusters: {n_clusters_ms}")

guardar_datasets_por_cluster(labels_ms, f"meanshift_bw{bw:.4f}", dataset_info)
plot_2d3d(X, labels_ms, f'Mean-Shift (bw={bw:.3f})')

# --- 3.4 Gaussian Mixture Models (EM) ---
print("\n--- GMM (Expectation-Maximization) ---")
bics = []
rango_comp = range(1, MAX_K+1)
for n in rango_comp:
    gmm = GaussianMixture(n_components=n, random_state=RANDOM_STATE, covariance_type='full')
    gmm.fit(X)
    bics.append(gmm.bic(X))
    print(f"n_components={n:2d}  BIC={bics[-1]:.2f}")

n_optimo_gmm = rango_comp[np.argmin(bics)]
print(f"Número óptimo de componentes (BIC): {n_optimo_gmm}")

gmm_opt = GaussianMixture(n_components=n_optimo_gmm, random_state=RANDOM_STATE, covariance_type='full')
labels_gmm = gmm_opt.fit_predict(X)

guardar_datasets_por_cluster(labels_gmm, f"gmm_n{n_optimo_gmm}", dataset_info)

# Gráfico del BIC
plt.figure(figsize=(6,4))
plt.plot(rango_comp, bics, marker='o')
plt.axvline(n_optimo_gmm, color='r', linestyle='--', label=f'Óptimo={n_optimo_gmm}')
plt.title('Selección del número de componentes (BIC)')
plt.xlabel('Componentes')
plt.ylabel('BIC')
plt.legend()
plt.grid(True)
plt.show()

plot_2d3d(X, labels_gmm, f'GMM (n={n_optimo_gmm})')

# --- 3.5 Agrupamiento Jerárquico Aglomerativo ---
print("\n--- Aglomerativo Jerárquico ---")
print(f"Usando n_clusters = {k_optimo} (mismo que K-means)")
agg = AgglomerativeClustering(n_clusters=k_optimo, linkage='ward')
labels_agg = agg.fit_predict(X)

guardar_datasets_por_cluster(labels_agg, f"aglomerativo_n{k_optimo}", dataset_info)
plot_2d3d(X, labels_agg, f'Aglomerativo (n_clusters={k_optimo})')

print("¡Todos los análisis terminados!")