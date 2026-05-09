# REFERENCIA RÁPIDA - Q-LEARNING SYSTEM

## Archivos Creados ✅

```
scripts/q-learning/entrenamiento/
├── q-learing.py              [1000+ líneas] Motor principal de entrenamiento
├── validation.py             [500+ líneas]  Validación y análisis
├── load_model.py             [350+ líneas]  Carga y uso de modelos
├── run_training.py           [100+ líneas]  Ejecución automática
├── README.md                 Documentación técnica completa
├── QUICK_START.md            Guía paso a paso
├── RESUMEN.md                Resumen ejecutivo
└── requirements_qlearning.txt Dependencias Python
```

---

## Inicio Rápido (3 opciones)

### ⚡ Opción 1: TODO AUTOMÁTICO (Recomendado)
```bash
cd scripts\q-learning\entrenamiento
python run_training.py
```
✓ Instala dependencias  
✓ Entrena Q-Learning  
✓ Valida resultados  
✓ Demuestra modelos  

### 📋 Opción 2: Paso a Paso
```bash
# 1. Instalar
pip install psycopg2-binary optuna numpy pandas

# 2. Entrenar
python q-learing.py

# 3. Validar
python validation.py results/

# 4. Usar
python load_model.py results/
```

### 📊 Opción 3: Solo Análisis
```bash
python validation.py results/
python load_model.py results/
```

---

## Lo Que Se Entrega

| Componente | Descripción |
|-----------|------------|
| **160 Estados** | cluster0_fase0 ... cluster9_fase15 |
| **95 Acciones** | Del database PostgreSQL |
| **3 Políticas** | Una por fold (fold1, fold2, fold3) |
| **Q-Tables** | Matrices 160×95 de valores Q |
| **Hiperparámetros** | Optimizados con Optuna (50 trials) |
| **Validación** | Reporte completo con análisis |

---

## Salida (results/)

```
results/
├── fold1/policy.json          ← 160 mappings estado→acción
├── fold2/policy.json          ← Otra política independiente
├── fold3/policy.json          ← Tercera política
├── fold1/q_table.npy          ← Matriz completa de Q-values
├── fold1/hyperparameters.json ← Parámetros óptimos encontrados
├── summary.json               ← Resumen general
└── validation_report.json     ← Análisis de validación
```

---

## Uso: Predicción en Código

```python
from load_model import ModelEnsemble

# Cargar
ensemble = ModelEnsemble('results')

# Predicción
state = 'cluster5_fase10'
action = ensemble.get_consensus_action(state)
q_value = ensemble.get_ensemble_q_value(state)

print(f"Estado: {state}")
print(f"Acción: {action}")
print(f"Q-Value: {q_value:.6f}")
```

---

## Política (Ejemplo)

**Archivo**: `results/fold1/policy.json`

```json
{
  "cluster0_fase0": {
    "action": "preprocessing_step",
    "q_value": 2.456789
  },
  "cluster0_fase1": {
    "action": "feature_selection",
    "q_value": 1.234567
  },
  ...
  "cluster9_fase15": {
    "action": "model_evaluation",
    "q_value": 3.123456
  }
}
```

---

## Tiempo de Ejecución

| Tarea | Duración |
|-------|----------|
| Instalación deps | 2-3 min |
| Entrenamiento (150 episodes total) | 20-30 min |
| Validación | 1-2 min |
| **TOTAL** | **25-35 min** |

---

## Verificación de Instalación

```bash
# Verificar Python
python --version  # 3.8+

# Verificar PostgreSQL
psql -h localhost -U postgres -d meta_automl -c "SELECT COUNT(*) FROM pipelines_folds;"

# Verificar archivos
dir scripts\q-learning\entrenamiento
```

---

## Cambios Comunes

### Reducir tiempo de entrenamiento
```python
# En q-learing.py, línea 480:
trainer.train_fold(fold, n_trials=20)  # Reducir de 50 a 20
```

### Cambiar credenciales BD
```python
# En q-learing.py, línea 475:
db_config = {
    'host': 'localhost',
    'port': 5432,
    'database': 'meta_automl',
    'user': 'postgres',
    'password': '123456'
}
```

### Agregar más folds
```python
# En q-learing.py, línea 482:
for fold in ['fold1', 'fold2', 'fold3', 'fold4']:
    trainer.train_fold(fold, n_trials=50)
```

---

## Troubleshooting

| Error | Solución |
|-------|----------|
| "Connection refused" | Inicia PostgreSQL |
| "Table not found" | Verifica tabla pipelines_folds |
| "No such file" | Verifica centroides_k10.csv en data/ |
| "ImportError: optuna" | pip install optuna |

---

## Documentación Completa

- **RESUMEN.md** - Resumen ejecutivo
- **README.md** - Documentación técnica
- **QUICK_START.md** - Guía paso a paso
- **REFERENCIA_RAPIDA.md** - Este archivo

---

## Archivos de Código Fuente

### **q-learing.py**
Motor principal. Contiene:
- DatabaseConnector
- StateProcessor
- QLearningAgent
- DataGenerator
- QLearningTrainer

**Uso**: `python q-learing.py`

### **validation.py**
Valida y analiza resultados. Contiene:
- PolicyAnalyzer
- ValidationUtils
- print_validation_report()

**Uso**: `python validation.py results/`

### **load_model.py**
Carga modelos entrenados. Contiene:
- TrainedModel
- ModelEnsemble
- demo_usage()

**Uso**: `python load_model.py results/`

### **run_training.py**
Ejecución automática completa.

**Uso**: `python run_training.py`

---

## Próximos Pasos Sugeridos

1. **Ejecutar**: `python run_training.py`
2. **Revisar**: Archivos en `results/`
3. **Analizar**: `python validation.py results/`
4. **Experimentar**: `python load_model.py results/`
5. **Integrar**: Usar `ModelEnsemble` en tu código

---

## Especificaciones Técnicas

| Aspecto | Valor |
|--------|-------|
| Algoritmo | Q-Learning con epsilon-greedy |
| Estados | 160 (cluster+phase) |
| Acciones | 95 |
| Dimensiones | 185 (primeras de cada vector) |
| Clustering | Euclidean distance |
| Folds | 3 (K-Fold cross-validation) |
| Optimización | Optuna (TPE sampler) |
| Trials | 50 por fold |
| Reproducibilidad | Seed=42 |

---

## Sistema Completamente Funcional ✅

Todos los archivos están listos para usar. 
Simplemente ejecuta:

```bash
python run_training.py
```

¡Y listo! 🚀
