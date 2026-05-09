# Q-Learning Training Pipeline

This module implements a Q-Learning algorithm with Bayesian hyperparameter optimization using Optuna. It uses K-fold cross-validation (K=3) on pipeline data from a PostgreSQL database.

## Features

- **Database Integration**: Reads pipeline data directly from PostgreSQL
- **State Processing**: 
  - Parses vector representations of states
  - Replaces error flags (-1111.0 → -1, 2222.0 → 2)
  - Extracts first 185 dimensions
  - Maps to cluster+phase states using K-means centroides

- **Q-Learning Implementation**:
  - Epsilon-greedy action selection
  - Standard Q-Learning update rule with discount factor
  
- **Hyperparameter Optimization**:
  - Uses Optuna with Tree-structured Parzen Estimator (TPE) sampler
  - Optimizes: learning rate, discount factor, epsilon parameters, number of episodes
  - Performs 50 trials per fold (configurable)
  
- **Results**:
  - Saves Q-table for each fold
  - Exports optimal policy as JSON (state → best action mapping)
  - Saves hyperparameters and study results
  - Generates summary across all folds

## Requirements

Install dependencies:
```bash
pip install -r requirements_qlearning.txt
```

## Database Schema

The program expects a PostgreSQL table `pipelines_folds` with columns:
- `fold`: Fold identifier (fold1, fold2, fold3)
- `nombre_dataset`: Dataset name
- `num_pipeline`: Pipeline number
- `num_modelo`: Model number
- `paso_t`: Phase (0-15)
- `estado_actual`: Current state vector (pg.Vector format)
- `accion`: Action taken
- `estado_siguiente`: Next state vector (NULL for terminal states)
- `recompensa`: Reward (floating point)
- `tipo_tarea`: Task type (classification, regression, clustering)

## Configuration

Database credentials are hardcoded in the script but can be modified:
```python
db_config = {
    'host': 'localhost',
    'port': 5432,
    'database': 'meta_automl',
    'user': 'postgres',
    'password': '123456'
}
```

## Centroides Data

The program expects `centroides_k10.csv` in the `data/` directory with:
- `cluster_id`: Cluster identifier (0-9)
- `dim_0` to `dim_184`: 185 dimensions

## Output Structure

Results are saved in `results/` directory:
```
results/
├── fold1/
│   ├── q_table.npy          # Q-table as numpy array
│   ├── agent.pkl            # Serialized agent object
│   ├── policy.json          # State → Best Action mapping
│   └── hyperparameters.json # Best hyperparameters
├── fold2/
│   ├── q_table.npy
│   ├── agent.pkl
│   ├── policy.json
│   └── hyperparameters.json
├── fold3/
│   ├── q_table.npy
│   ├── agent.pkl
│   ├── policy.json
│   └── hyperparameters.json
└── summary.json             # Overall summary
```

## Running the Training

```bash
python q-learing.py
```

The program will:
1. Connect to PostgreSQL
2. Load all actions from the database
3. Load centroides from CSV
4. Extract all possible states from data
5. For each fold (fold1, fold2, fold3):
   - Load fold data
   - Run Optuna optimization (50 trials)
   - Train final model with best hyperparameters
   - Save results

## Output Example: Policy

The `policy.json` file contains:
```json
{
  "cluster0_fase0": {
    "action": "preprocessing_step1",
    "q_value": 2.45
  },
  "cluster0_fase1": {
    "action": "model_selection",
    "q_value": 1.89
  },
  ...
}
```

## Key Classes

### DatabaseConnector
Manages PostgreSQL connections and data fetching.

### StateProcessor
Handles vector parsing, error flag replacement, and state-to-cluster mapping.

### QLearningAgent
Implements the Q-Learning algorithm with epsilon-greedy exploration.

### DataGenerator
Generates training transitions from database records.

### QLearningTrainer
Orchestrates the entire training pipeline with Optuna optimization.

## Performance Metrics

Each fold's training:
- Optimizes based on average reward over last 50 episodes
- Records all episode rewards for convergence analysis
- Saves best hyperparameters and achieved reward

## Notes

- States are identified as "clusterX_faseY" format (e.g., "cluster0_fase5")
- Terminal states (where `estado_siguiente` is NULL) have no next state for Q-learning updates
- The algorithm uses vectorized operations with NumPy for efficiency
- Transitions are shuffled at each episode for better convergence
- Optuna uses TPE sampler for Bayesian optimization with seed=42 for reproducibility
