# GUÍA RÁPIDA DE EJECUCIÓN

## Requisitos Previos

✓ PostgreSQL corriendo localmente en localhost:5432  
✓ Base de datos `meta_automl` con tabla `pipelines_folds`  
✓ Archivo `data/centroides_k10.csv` en el proyecto  
✓ Python 3.8+ con pip  

## Paso 1: Instalar Dependencias

```bash
# Navega a la carpeta del proyecto
cd C:\Users\Asus\Documents\VSCode\tesis\procesamiento

# Instala las librerías necesarias
pip install -r requirements_qlearning.txt
```

## Paso 2: Ejecutar Entrenamiento

### Opción A: Automático (Recomendado)

```bash
cd scripts\q-learning\entrenamiento
python run_training.py
```

Este script ejecutará automáticamente:
1. Instalación de dependencias
2. Entrenamiento Q-Learning
3. Validación de resultados
4. Demostración de modelos

### Opción B: Paso a Paso

```bash
# 1. Entrenar
cd scripts\q-learning\entrenamiento
python q-learing.py

# 2. Validar resultados
python validation.py results/

# 3. Cargar y usar modelos
python load_model.py results/
```

## Paso 3: Revisar Resultados

Los resultados se guardan en `scripts\q-learning\entrenamiento\results\`:

```
results/
├── fold1/
│   ├── q_table.npy              ← Tabla Q completa (matriz numpy)
│   ├── agent.pkl                ← Agente serializado (pickle)
│   ├── policy.json              ← POLÍTICA FINAL (estados → acciones)
│   └── hyperparameters.json     ← Hiperparámetros óptimos
├── fold2/                        ← Mismo para fold 2
├── fold3/                        ← Mismo para fold 3
├── summary.json                  ← Resumen general
└── validation_report.json        ← Reporte de validación
```

### Archivo de Política (policy.json)

```json
{
  "cluster0_fase0": {
    "action": "preprocessing_step",
    "q_value": 2.4567
  },
  "cluster0_fase1": {
    "action": "feature_selection",
    "q_value": 1.8923
  },
  ...
  "cluster9_fase15": {
    "action": "model_evaluation",
    "q_value": 3.1234
  }
}
```

Tienes una política completa para cada fold (160 estados cada una).

## Paso 4: Usar los Modelos Entrenados

### En tu código Python:

```python
from load_model import ModelEnsemble
from pathlib import Path

# Cargar todos los modelos (3 folds)
results_dir = Path('scripts/q-learning/entrenamiento/results')
ensemble = ModelEnsemble(results_dir)

# Obtener acción de consenso para un estado
state = 'cluster0_fase5'
action = ensemble.get_consensus_action(state)
print(f"Para estado {state}, acción recomendada: {action}")

# Obtener Q-value promedio
q_value = ensemble.get_ensemble_q_value(state)
print(f"Q-value: {q_value:.6f}")

# Ver recomendaciones de todos los folds
recommendations = ensemble.get_all_recommendations(state)
for fold, info in recommendations.items():
    print(f"{fold}: {info['action']} (Q={info['q_value']:.6f})")

# Ver top-5 acciones para un estado (en fold1)
top_actions = ensemble.models['fold1'].get_top_actions(state, top_k=5)
for i, (action, q_val) in enumerate(top_actions.items(), 1):
    print(f"{i}. {action}: {q_val:.6f}")
```

## Monitoreo del Entrenamiento

Durante la ejecución verás:

```
2026-05-09 14:23:45 - INFO - Trainer initialized with 95 actions
2026-05-09 14:23:45 - INFO - Loaded 10 centroides
2026-05-09 14:23:46 - INFO - Extracting states from all folds...
2026-05-09 14:23:50 - INFO - Total states extracted: 160

============================================================
Training on fold1
============================================================
2026-05-09 14:23:51 - INFO - Retrieved 5000 records from fold1
2026-05-09 14:23:51 - INFO - Generated 5000 transitions
2026-05-09 14:23:52 - INFO - Starting Optuna optimization with 50 trials...

[Progreso de Optuna: 0%|  | 0/50]
...
[Progreso de Optuna: 100%|██████████| 50/50]

2026-05-09 14:35:20 - INFO - Best trial reward: 45.6234
2026-05-09 14:35:20 - INFO - Best parameters: {'learning_rate': 0.1234, ...}
2026-05-09 14:35:25 - INFO - Saved fold1 results to results/fold1
```

## Solución de Problemas

### Error: "Connection refused"
```
Problem: No se puede conectar a PostgreSQL
Solution: Verifica que PostgreSQL esté corriendo:
- Windows: Services → PostgreSQL
- O inicia manualmente el servidor
```

### Error: "Table pipelines_folds not found"
```
Problem: La tabla no existe en la BD
Solution: Verifica el nombre y que existan datos en fold1, fold2, fold3
```

### Error: "centroides_k10.csv not found"
```
Problem: Archivo de centroides no existe
Solution: Verifica que exista en data/centroides_k10.csv
```

### Entrenamiento lento
```
Explanation: Optuna optimiza 50 trials × 3 folds = 150 entrenamientos
Expected time: 15-30 minutos dependiendo del hardware
Tip: Puedes reducir n_trials en la llamada trainer.train_fold(fold, n_trials=20)
```

## Estructura de Salida Esperada

```
✓ 160 estados (10 clusters × 16 fases)
✓ 95 acciones (del database)
✓ 3 folds entrenados independientemente
✓ Política final: 160 × 3 = 480 mappings estado→acción
✓ Q-table: 160 estados × 95 acciones (cada fold)
✓ Validación de diversidad de políticas entre folds
✓ Comparación de Q-tables entre folds
```

## Análisis de Resultados

### Ver reporte de validación:

```bash
python validation.py results/
```

Esto muestra:
- Validez de estructura
- Estadísticas de políticas
- Análisis de Q-tables
- Acuerdo entre folds
- Diversidad de políticas

### Interpretar la política:

```python
import json

# Cargar política de fold1
with open('results/fold1/policy.json') as f:
    policy = json.load(f)

# Ver algunos ejemplos
for state in list(policy.keys())[:10]:
    action = policy[state]['action']
    q_val = policy[state]['q_value']
    print(f"{state:20} → {action:30} (Q={q_val:7.4f})")
```

## Próximos Pasos

1. **Análisis**: Revisar `results/summary.json` y `results/validation_report.json`
2. **Predicciones**: Usar `load_model.py` para hacer predicciones
3. **Mejora**: Ajustar hiperparámetros o aumentar trials si es necesario
4. **Despliegue**: Usar los modelos en tu aplicación principal

---

## Contacto/Notas

Si necesitas:
- Cambiar número de trials: Edita `trainer.train_fold(fold, n_trials=XX)`
- Cambiar configuración DB: Edita `db_config` en `q-learing.py`
- Agregar más folds: Agrega a loop en `trainer.initialize()`

¡El programa está listo para usar! 🚀
