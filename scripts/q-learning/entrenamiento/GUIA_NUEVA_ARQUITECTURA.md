# GUÍA: NUEVA ARQUITECTURA CON K-FOLD CV

## Cambio Principal

El sistema ahora implementa un pipeline COMPLETO de validación cruzada:

```
[K-Fold CV] → [Selecciona Mejor] → [Entrena Final] → [Política Óptima]
```

**ANTES**: Entrenaba 3 modelos independientes, guardaba 3 políticas.  
**AHORA**: Evalúa los 3 modelos, elige el mejor, lo reentrena con TODOS los datos, guarda UNA política final.

---

## 4 FASES DEL NUEVO PIPELINE

### FASE 1: K-Fold Cross-Validation
```
Para cada fold (fold1, fold2, fold3):
  - Cargar datos del fold
  - Optimizar hiperparámetros con Optuna (50 trials)
  - Entrenar modelo con mejores parámetros
  - Evaluar rendimiento
  - Guardar resultados en cv_results/fold1/
```

### FASE 2: Selección de Mejor Modelo
```
Comparar rendimiento promedio en los 3 folds:
  fold1: avg_reward = 45.62 ✓ MEJOR
  fold2: avg_reward = 44.89
  fold3: avg_reward = 45.23

→ Seleccionar hiperparámetros de fold1
→ Estos se usarán para el modelo final
```

### FASE 3: Entrenamiento Final
```
Combinar todos los datos:
  fold1: 5000 registros
  fold2: 5100 registros  
  fold3: 4900 registros
  ───────────────────────
  TOTAL: 15000 registros

Entrenar ÚNICO modelo con:
  - Todos los 15000 registros
  - Hiperparámetros óptimos (de Fase 2)
  - 300 episodios de entrenamiento

Resultado: ¡Modelo final único y robusto!
```

### FASE 4: Guardar Modelo Final
```
results/final_model/
  ├── policy.json ← 160 ESTADOS → ACCIONES (USAR ESTA)
  ├── agent.pkl
  ├── q_table.npy
  ├── hyperparameters.json
  └── metrics.json
```

---

## Ejecución

### Opción 1: Automático (Recomendado)
```bash
cd scripts\q-learning\entrenamiento
python run_training.py
```

### Opción 2: Manual
```bash
python q-learing.py
```

Ambos ejecutan las 4 fases automáticamente.

---

## Resultados

### Durante Ejecución: Ver Progreso

```
======================================================================
PHASE 1: K-FOLD CROSS-VALIDATION
======================================================================
Training on fold1...
Best trial reward: 45.6234
Evaluation metrics:
  Avg Reward: 45.6234
  State Coverage: 160

Training on fold2...
Training on fold3...

======================================================================
PHASE 2: MODEL SELECTION
======================================================================
fold1: avg_reward = 45.6234
fold2: avg_reward = 44.8900
fold3: avg_reward = 45.2345
Average: 45.2493

Best performing fold: fold1
Best parameters: {...}

======================================================================
PHASE 3: FINAL MODEL TRAINING
======================================================================
Loading all fold data...
Total combined data: 15000 records

Training final model with 300 episodes...
Episode 30/300: avg_reward=43.23
...
Episode 300/300: avg_reward=46.89

Final model metrics:
  Avg Reward: 46.8901
  State Coverage: 160

======================================================================
PHASE 4: SAVING FINAL MODEL
======================================================================
✓ Final model saved to: results/final_model
```

### Archivos Generados

```
results/
├── cv_results/                    (Resultados de CV para referencia)
│   ├── fold1/
│   │   ├── policy.json
│   │   ├── q_table.npy
│   │   ├── hyperparameters.json
│   │   └── agent.pkl
│   ├── fold2/ (igual)
│   └── fold3/ (igual)
│
├── final_model/                   ⭐ USAR ESTE
│   ├── policy.json        ← 160 mappings estado→acción (ÓPTIMO)
│   ├── q_table.npy        ← Q-table final 160×95
│   ├── agent.pkl          ← Modelo entrenado
│   ├── hyperparameters.json ← Parámetros seleccionados
│   └── metrics.json       ← Métricas finales
│
└── summary.json           (Resumen del pipeline)
```

---

## Usar el Modelo Final

### Opción 1: Cargar Política JSON
```python
import json

with open('results/final_model/policy.json') as f:
    policy = json.load(f)

# Usar para predicción
state = 'cluster5_fase10'
action = policy[state]['action']
q_value = policy[state]['q_value']

print(f"Para {state}: acción={action}, Q={q_value:.4f}")
```

### Opción 2: Usar Agente Completo
```python
from load_model import TrainedModel
from pathlib import Path

model = TrainedModel(Path('results/final_model'))

# Mejor acción para un estado
action = model.policy['cluster0_fase0']['action']

# Todas las acciones ordenadas
top_actions = model.get_top_actions('cluster0_fase0', top_k=5)
```

### Opción 3: Ensemble (comparar CV vs Final)
```python
from load_model import ModelEnsemble

# Cargar CV folds
ensemble = ModelEnsemble('results')

# Acción de consenso en folds
cv_action = ensemble.get_consensus_action('cluster5_fase10')

# Cargar modelo final
final_model = TrainedModel(Path('results/final_model'))
final_action = final_model.policy['cluster5_fase10']['action']

print(f"CV consensus: {cv_action}")
print(f"Final model:  {final_action}")
```

---

## Ventajas de la Nueva Arquitectura

✅ **Mejor validación**: Evalúa en múltiples splits  
✅ **Modelo robusto**: Entrenado con 100% de datos  
✅ **Hiperparámetros óptimos**: Seleccionados por CV  
✅ **Una política final**: No conflictos entre modelos  
✅ **Auditable**: Se guardan resultados intermedios (cv_results/)  
✅ **Reproducible**: Seed=42 + logs detallados  

---

## Tiempo de Ejecución

| Fase | Duración |
|------|----------|
| Fase 1 (CV) | 25-35 min |
| Fase 2 (Selección) | 1 min |
| Fase 3 (Final) | 5-10 min |
| Fase 4 (Guardado) | 1 min |
| **TOTAL** | **35-50 min** |

---

## Importante: ¿Cuál Usar?

```
❌ NO USAR: results/cv_results/fold1/policy.json
            (Solo para validación y análisis)

✅ USAR: results/final_model/policy.json
         (Modelo final óptimo)
```

El modelo final está entrenado con 15000 registros y es el que debe ser usado en producción.

---

## Validación de Resultados

```bash
# Ver reporte detallado
python validation.py results/

# Cargar y demostrar modelos
python load_model.py results/
```

---

## Diferencia con Versión Anterior

| Aspecto | Antes | Ahora |
|--------|-------|-------|
| Número de modelos | 3 | 1 final + 3 CV |
| Datos de entrenamiento | 1/3 (cada fold) | 3/3 (todos) |
| Hiperparámetros | 3 diferentes | 1 óptimo |
| Políticas generadas | 3 | 4 (3 CV + 1 final) |
| Qué usar en producción | Ensemble | Modelo final único |

---

## Comandos Rápidos

```bash
# Ejecutar todo
python run_training.py

# Solo entrenar
python q-learing.py

# Ver resultados
python validation.py results/

# Usar modelo final
python -c "import json; p = json.load(open('results/final_model/policy.json')); print(p['cluster0_fase0'])"
```

---

**¡El sistema ahora es más robusto y produce un modelo único optimal!** 🎯
