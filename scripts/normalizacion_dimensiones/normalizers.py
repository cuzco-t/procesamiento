import numpy as np
from abc import ABC, abstractmethod

ERROR_FLAGS = (-1111, 2222)
REPLACE_FLAGS = {-1111: -1, 2222: 2}

class BaseNormalizer(ABC):
    """
    Clase base para normalizadores. Maneja las banderas de error comunes.
    """
    def __init__(self, error_flags=None, replace_flags=None):
        self.error_flags = error_flags if error_flags is not None else ERROR_FLAGS
        self.replace_flags = replace_flags if replace_flags is not None else REPLACE_FLAGS
        self.params_ = {}   # Parámetros aprendidos (por dimensión)
    
    def fit(self, data_matrix):
        """
        data_matrix: list of list, shape (n_samples, n_features)
        Aprende los parámetros necesarios para normalizar, ignorando las banderas de error.
        """
        self.n_features_ = len(data_matrix[0]) if data_matrix else 0
        self._check_dimensions(data_matrix)
        self._fit(data_matrix)
        return self
    
    @abstractmethod
    def _fit(self, data_matrix):
        pass
    
    def transform(self, data_matrix):
        """
        Aplica la normalización y sustituye las banderas de error.
        Retorna la matriz normalizada (list of list).
        """
        data_arr = np.array(data_matrix, dtype=float)
        normalized = np.zeros_like(data_arr)
        for j in range(self.n_features_):
            col = data_arr[:, j]
            mask_flag = np.isin(col, self.error_flags)
            mask_normal = ~mask_flag
            # Aplicar reemplazo a las banderas
            for flag, replacement in self.replace_flags.items():
                flag_mask = col == flag
                normalized[:, j][flag_mask] = replacement
            # Transformar valores normales
            if mask_normal.any():
                normalized[:, j][mask_normal] = self._transform_column(
                    col[mask_normal], j
                )
            # Si no hay valores normales, dejar las banderas ya reemplazadas
        return normalized.tolist()
    
    def fit_transform(self, data_matrix):
        self.fit(data_matrix)
        return self.transform(data_matrix)
    
    @abstractmethod
    def _transform_column(self, valid_values, feature_idx):
        """Transforma únicamente los valores válidos (sin banderas) de una columna."""
        pass
    
    def get_params(self):
        """Devuelve un diccionario con los parámetros aprendidos por dimensión."""
        return self.params_
    
    def _check_dimensions(self, data_matrix):
        if not data_matrix:
            return
        n_features = len(data_matrix[0])
        for row in data_matrix:
            if len(row) != n_features:
                raise ValueError("Todas las filas deben tener la misma cantidad de dimensiones")


class MinMaxNormalizer(BaseNormalizer):
    """
    Normalización min‑max ignorando banderas.
    Reemplazo de banderas: -1111 -> -1, 2222 -> 2.
    Escalado: (x - min) / (max - min)
    """
    def _fit(self, data_matrix):
        data_arr = np.array(data_matrix, dtype=float)
        self.params_['min'] = {}
        self.params_['max'] = {}
        for j in range(self.n_features_):
            col = data_arr[:, j]
            valid = col[~np.isin(col, self.error_flags)]
            if len(valid) == 0:
                # Sin valores válidos → min y max por defecto 0 y 1
                min_val, max_val = 0.0, 1.0
            else:
                min_val = np.min(valid)
                max_val = np.max(valid)
                if max_val == min_val:
                    # Si todos los valores válidos son iguales, evitamos división por cero
                    # ajustamos para que el rango sea al menos 1e-8
                    max_val = min_val + 1e-8
            self.params_['min'][j] = float(min_val)
            self.params_['max'][j] = float(max_val)
    
    def _transform_column(self, valid_values, feature_idx):
        min_val = self.params_['min'][feature_idx]
        max_val = self.params_['max'][feature_idx]
        return (valid_values - min_val) / (max_val - min_val)


class RobustNormalizer(BaseNormalizer):
    """
    Escalado robusto (mediana + IQR) ignorando banderas.
    Reemplazo: igual que MinMax.
    Fórmula: (x - mediana) / IQR
    """
    def _fit(self, data_matrix):
        data_arr = np.array(data_matrix, dtype=float)
        self.params_['median'] = {}
        self.params_['iqr'] = {}
        for j in range(self.n_features_):
            col = data_arr[:, j]
            valid = col[~np.isin(col, self.error_flags)]
            if len(valid) == 0:
                self.params_['median'][j] = 0.0
                self.params_['iqr'][j] = 1.0
            else:
                q1 = np.percentile(valid, 25)
                q3 = np.percentile(valid, 75)
                iqr = q3 - q1
                if iqr == 0:
                    iqr = 1e-8
                self.params_['median'][j] = float(np.median(valid))
                self.params_['iqr'][j] = float(iqr)
    
    def _transform_column(self, valid_values, feature_idx):
        median = self.params_['median'][feature_idx]
        iqr = self.params_['iqr'][feature_idx]
        return (valid_values - median) / iqr


class ZNormalizer(BaseNormalizer):
    """
    Normalización Z (media + desviación estándar) ignorando banderas.
    Reemplazo: igual.
    Fórmula: (x - media) / std
    """
    def _fit(self, data_matrix):
        data_arr = np.array(data_matrix, dtype=float)
        self.params_['mean'] = {}
        self.params_['std'] = {}
        for j in range(self.n_features_):
            col = data_arr[:, j]
            valid = col[~np.isin(col, self.error_flags)]
            if len(valid) < 2:
                self.params_['mean'][j] = 0.0
                self.params_['std'][j] = 1.0
            else:
                mean = np.mean(valid)
                std = np.std(valid, ddof=0)  # poblacional
                if std == 0:
                    std = 1e-8
                self.params_['mean'][j] = float(mean)
                self.params_['std'][j] = float(std)
    
    def _transform_column(self, valid_values, feature_idx):
        mean = self.params_['mean'][feature_idx]
        std = self.params_['std'][feature_idx]
        return (valid_values - mean) / std


def get_normalizer(name='minmax'):
    """Fábrica de normalizadores."""
    name = name.lower()
    if name == 'minmax':
        return MinMaxNormalizer()
    elif name == 'robust':
        return RobustNormalizer()
    elif name == 'zscore' or name == 'z':
        return ZNormalizer()
    else:
        raise ValueError(f"Tipo de normalización no soportado: {name}")