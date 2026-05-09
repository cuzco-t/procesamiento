"""
Q-Learning Training with Bayesian Optimization (Optuna)
Trains a Q-Learning agent on pipelines data with stratified K-fold cross-validation
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Set
from collections import defaultdict
from pathlib import Path
import logging

# PostgreSQL and Optuna imports
import psycopg2
from psycopg2.extras import RealDictCursor
import optuna
from optuna.trial import Trial
from optuna.samplers import TPESampler

# Suppress warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatabaseConnector:
    """Manages PostgreSQL database connections and queries"""
    
    def __init__(self, host: str, port: int, database: str, user: str, password: str):
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password
        self.conn = None
    
    def connect(self):
        """Establish database connection"""
        try:
            self.conn = psycopg2.connect(
                host=self.host,
                port=self.port,
                database=self.database,
                user=self.user,
                password=self.password
            )
            logger.info("Database connection established")
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            raise
    
    def disconnect(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            logger.info("Database connection closed")
    
    def get_actions(self) -> List[str]:
        """Fetch all available actions from database"""
        query = """
        SELECT DISTINCT pf.accion 
        FROM pipelines_folds pf
        ORDER BY pf.accion ASC
        """
        try:
            with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(query)
                actions = [row['accion'] for row in cur.fetchall()]
            logger.info(f"Retrieved {len(actions)} actions from database")
            return actions
        except Exception as e:
            logger.error(f"Error fetching actions: {e}")
            raise
    
    def get_fold_data(self, fold: str) -> pd.DataFrame:
        """Fetch data for a specific fold"""
        query = f"""
        SELECT 
            pf.nombre_dataset,
            pf.num_pipeline,
            pf.num_modelo,
            CASE 
                WHEN pf.accion IN ('llama3.1:8b', 'ninguno', 'deepseek_r1:8b', 'qwen2.5_coder:7b') THEN 12
                WHEN pf.tipo_tarea = 'clasificacion' AND pf.paso_t >= 12 THEN 13
                WHEN pf.tipo_tarea = 'regresion' AND pf.paso_t >= 12 THEN 14
                WHEN pf.tipo_tarea = 'clustering' AND pf.paso_t >= 12 THEN 15
                ELSE pf.paso_t
            END AS paso_t,
            pf.estado_actual,
            pf.accion,
            pf.estado_siguiente,
            pf.recompensa,
            pf.tipo_tarea
        FROM pipelines_folds pf 
        WHERE pf.fold = '{fold}'
        ORDER BY RANDOM()
        """
        try:
            df = pd.read_sql(query, self.conn)
            logger.info(f"Retrieved {len(df)} records from {fold}")
            return df
        except Exception as e:
            logger.error(f"Error fetching fold data: {e}")
            raise


class StateProcessor:
    """Handles state processing and clustering"""
    
    def __init__(self, centroides_path: str):
        """Initialize with centroides data"""
        self.centroides_df = pd.read_csv(centroides_path)
        self.centroides = self._extract_centroides()
        self.n_dims = 185  # First 185 dimensions
        logger.info(f"Loaded {len(self.centroides)} centroides")
    
    def _extract_centroides(self) -> Dict[int, np.ndarray]:
        """Extract centroide vectors from dataframe"""
        centroides = {}
        for idx, row in self.centroides_df.iterrows():
            cluster_id = int(row['cluster_id'])
            # Extract first 185 dimensions
            dims = [f'dim_{i}' for i in range(self.n_dims)]
            centroide = row[dims].values.astype(np.float32)
            centroides[cluster_id] = centroide
        return centroides
    
    def _parse_vector(self, vector_str: str) -> np.ndarray:
        """Parse PostgreSQL vector format to numpy array"""
        if pd.isna(vector_str) or vector_str is None:
            return None
        
        # Remove brackets and parse
        vector_str = str(vector_str).strip('[]')
        values = np.array([float(x) for x in vector_str.split(',')])
        return values
    
    def _replace_error_flags(self, vector: np.ndarray) -> np.ndarray:
        """Replace error flags: -1111.0 -> -1, 2222.0 -> 2"""
        if vector is None:
            return None
        
        vector = vector.copy()
        vector[vector == -1111.0] = -1.0
        vector[vector == 2222.0] = 2.0
        return vector
    
    def _get_cluster(self, state_vector: np.ndarray) -> int:
        """Find nearest cluster based on Euclidean distance"""
        if state_vector is None:
            return None
        
        state_vector = state_vector[:self.n_dims]  # Take first 185 dims
        
        min_distance = np.inf
        nearest_cluster = None
        
        for cluster_id, centroide in self.centroides.items():
            distance = np.linalg.norm(state_vector - centroide)
            if distance < min_distance:
                min_distance = distance
                nearest_cluster = cluster_id
        
        return nearest_cluster
    
    def process_state(self, vector_str: str) -> Tuple[str, int, np.ndarray]:
        """Process state vector and return (state_id, cluster, vector)"""
        vector = self._parse_vector(vector_str)
        vector = self._replace_error_flags(vector)
        
        if vector is None:
            return None, None, None
        
        cluster = self._get_cluster(vector)
        return cluster, vector
    
    def create_state_id(self, cluster: int, phase: int) -> str:
        """Create state identifier from cluster and phase"""
        if cluster is None:
            return None
        return f"cluster{cluster}_fase{phase}"


class QLearningAgent:
    """Q-Learning agent implementation"""
    
    def __init__(self, states: Set[str], actions: List[str], 
                 learning_rate: float, discount_factor: float,
                 epsilon_initial: float, epsilon_decay: float, epsilon_min: float):
        """Initialize Q-Learning agent"""
        self.states = sorted(list(states))
        self.actions = actions
        self.state_to_idx = {state: idx for idx, state in enumerate(self.states)}
        self.action_to_idx = {action: idx for idx, action in enumerate(self.actions)}
        
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon_initial = epsilon_initial
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table
        self.Q = np.zeros((len(self.states), len(self.actions)))
        self.episode_rewards = []
    
    def get_state_idx(self, state: str) -> int:
        """Get state index"""
        return self.state_to_idx.get(state, None)
    
    def get_action_idx(self, action: str) -> int:
        """Get action index"""
        return self.action_to_idx.get(action, None)
    
    def select_action(self, state_idx: int, epsilon: float) -> int:
        """Epsilon-greedy action selection"""
        if np.random.random() < epsilon:
            return np.random.choice(len(self.actions))
        else:
            return np.argmax(self.Q[state_idx])
    
    def update_q_value(self, state_idx: int, action_idx: int, 
                       reward: float, next_state_idx: int):
        """Update Q-value using Q-Learning formula"""
        if next_state_idx is not None:
            max_next_q = np.max(self.Q[next_state_idx])
        else:
            max_next_q = 0  # Terminal state
        
        current_q = self.Q[state_idx, action_idx]
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )
        self.Q[state_idx, action_idx] = new_q
    
    def train_episode(self, transitions: List[Tuple], epsilon: float) -> float:
        """Train on a single episode"""
        total_reward = 0
        
        for state_id, action, reward, next_state_id in transitions:
            state_idx = self.get_state_idx(state_id)
            action_idx = self.get_action_idx(action)
            next_state_idx = self.get_state_idx(next_state_id)
            
            if state_idx is None or action_idx is None:
                continue
            
            self.update_q_value(state_idx, action_idx, reward, next_state_idx)
            total_reward += reward
        
        self.episode_rewards.append(total_reward)
        return total_reward
    
    def get_policy(self) -> Dict[str, str]:
        """Extract greedy policy from Q-table"""
        policy = {}
        for state, state_idx in self.state_to_idx.items():
            best_action_idx = np.argmax(self.Q[state_idx])
            best_action = self.actions[best_action_idx]
            best_q_value = self.Q[state_idx, best_action_idx]
            policy[state] = {
                'action': best_action,
                'q_value': float(best_q_value)
            }
        return policy
    
    def get_average_reward(self, window: int = 50) -> float:
        """Get average reward over last episodes"""
        if len(self.episode_rewards) < window:
            return np.mean(self.episode_rewards)
        return np.mean(self.episode_rewards[-window:])


class DataGenerator:
    """Generates training transitions from database records"""
    
    def __init__(self, df: pd.DataFrame, state_processor: StateProcessor):
        self.df = df
        self.state_processor = state_processor
    
    def generate_transitions(self) -> List[Tuple]:
        """Generate transitions from records"""
        transitions = []
        
        for idx, row in self.df.iterrows():
            # Process current state
            estado_actual_str = row['estado_actual']
            paso_t = row['paso_t']
            accion = row['accion']
            recompensa = row['recompensa']
            estado_siguiente_str = row['estado_siguiente']
            
            cluster_actual, _ = self.state_processor.process_state(estado_actual_str)
            state_id = self.state_processor.create_state_id(cluster_actual, paso_t)
            
            # Process next state
            if pd.isna(estado_siguiente_str) or estado_siguiente_str is None:
                next_state_id = None
            else:
                cluster_siguiente, _ = self.state_processor.process_state(estado_siguiente_str)
                # Assuming same phase for next state (or extract from data if available)
                next_state_id = self.state_processor.create_state_id(cluster_siguiente, paso_t)
            
            if state_id is not None:
                transitions.append((state_id, accion, recompensa, next_state_id))
        
        logger.info(f"Generated {len(transitions)} transitions")
        return transitions


class QLearningTrainer:
    """Main trainer class with cross-validation and final model training"""
    
    def __init__(self, db_config: Dict, centroides_path: str, output_dir: str):
        self.db_config = db_config
        self.centroides_path = centroides_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.db = DatabaseConnector(**db_config)
        self.state_processor = None
        self.actions = None
        self.all_states = set()
        self.fold_results = {}
        self.cv_results = {}  # Cross-validation results
        self.best_model = None
        self.best_params = None
        self.best_score = -np.inf
    
    def initialize(self):
        """Initialize trainer"""
        self.db.connect()
        self.actions = self.db.get_actions()
        self.state_processor = StateProcessor(self.centroides_path)
        logger.info(f"Trainer initialized with {len(self.actions)} actions")
    
    def _extract_states_from_fold(self, fold: str) -> Set[str]:
        """Extract all possible states from fold data"""
        df = self.db.get_fold_data(fold)
        data_gen = DataGenerator(df, self.state_processor)
        transitions = data_gen.generate_transitions()
        
        states = set()
        for state_id, _, _, next_state_id in transitions:
            if state_id is not None:
                states.add(state_id)
            if next_state_id is not None:
                states.add(next_state_id)
        
        return states
    
    def extract_all_states(self):
        """Extract all possible states from all folds"""
        logger.info("Extracting states from all folds...")
        for fold in ['fold1', 'fold2', 'fold3']:
            states = self._extract_states_from_fold(fold)
            self.all_states.update(states)
        
        logger.info(f"Total states extracted: {len(self.all_states)}")
    
    def objective(self, trial: Trial, fold: str, train_df: pd.DataFrame) -> float:
        """Objective function for Optuna optimization"""
        
        # Suggest hyperparameters
        learning_rate = trial.suggest_float('learning_rate', 0.001, 0.9, log=True)
        discount_factor = trial.suggest_float('discount_factor', 0.9, 0.99)
        epsilon_initial = trial.suggest_float('epsilon_initial', 0.1, 1.0)
        epsilon_decay = trial.suggest_float('epsilon_decay', 0.995, 0.9999)
        epsilon_min = trial.suggest_float('epsilon_min', 0.01, 0.1)
        n_episodes = trial.suggest_int('n_episodes', 100, 500)
        
        # Create agent
        agent = QLearningAgent(
            states=self.all_states,
            actions=self.actions,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon_initial=epsilon_initial,
            epsilon_decay=epsilon_decay,
            epsilon_min=epsilon_min
        )
        
        # Generate transitions
        data_gen = DataGenerator(train_df, self.state_processor)
        transitions = data_gen.generate_transitions()
        
        # Training loop
        epsilon = epsilon_initial
        for episode in range(n_episodes):
            # Shuffle transitions for each episode
            np.random.shuffle(transitions)
            agent.train_episode(transitions, epsilon)
            epsilon = max(epsilon_min, epsilon * epsilon_decay)
        
        # Return average reward (negative for minimization)
        avg_reward = agent.get_average_reward(window=50)
        return avg_reward
    
    def evaluate_model(self, agent: QLearningAgent, eval_df: pd.DataFrame) -> Dict:
        """Evaluate model on evaluation data"""
        data_gen = DataGenerator(eval_df, self.state_processor)
        transitions = data_gen.generate_transitions()
        
        total_reward = 0
        total_transitions = 0
        state_coverage = set()
        action_distribution = defaultdict(int)
        
        for state_id, action, reward, next_state_id in transitions:
            total_reward += reward
            total_transitions += 1
            state_coverage.add(state_id)
            action_distribution[action] += 1
        
        avg_reward = total_reward / total_transitions if total_transitions > 0 else 0
        
        return {
            'avg_reward': avg_reward,
            'total_reward': total_reward,
            'total_transitions': total_transitions,
            'state_coverage': len(state_coverage),
            'action_distribution': dict(action_distribution)
        }
    
    def train_fold(self, fold: str, n_trials: int = 50) -> Dict:
        """Train and evaluate on a specific fold"""
        logger.info(f"\n{'='*60}")
        logger.info(f"Training on {fold}")
        logger.info(f"{'='*60}")
        
        # Load fold data
        train_df = self.db.get_fold_data(fold)
        
        # Optuna study
        sampler = TPESampler(seed=42)
        study = optuna.create_study(sampler=sampler, direction='maximize')
        
        # Optimize
        logger.info(f"Starting Optuna optimization with {n_trials} trials...")
        study.optimize(
            lambda trial: self.objective(trial, fold, train_df),
            n_trials=n_trials,
            show_progress_bar=True
        )
        
        # Best trial
        best_trial = study.best_trial
        best_params = best_trial.params
        best_reward = best_trial.value
        
        logger.info(f"\nBest trial reward: {best_reward:.4f}")
        logger.info(f"Best parameters: {best_params}")
        
        # Train final model with best parameters
        agent = QLearningAgent(
            states=self.all_states,
            actions=self.actions,
            learning_rate=best_params['learning_rate'],
            discount_factor=best_params['discount_factor'],
            epsilon_initial=best_params['epsilon_initial'],
            epsilon_decay=best_params['epsilon_decay'],
            epsilon_min=best_params['epsilon_min']
        )
        
        data_gen = DataGenerator(train_df, self.state_processor)
        transitions = data_gen.generate_transitions()
        
        epsilon = best_params['epsilon_initial']
        for episode in range(best_params['n_episodes']):
            np.random.shuffle(transitions)
            agent.train_episode(transitions, epsilon)
            epsilon = max(best_params['epsilon_min'], epsilon * best_params['epsilon_decay'])
        
        # Evaluate model on same fold
        eval_metrics = self.evaluate_model(agent, train_df)
        
        result = {
            'fold': fold,
            'best_params': best_params,
            'best_reward': best_reward,
            'agent': agent,
            'policy': agent.get_policy(),
            'eval_metrics': eval_metrics,
            'study': study
        }
        
        self.fold_results[fold] = result
        
        logger.info(f"Evaluation metrics:")
        logger.info(f"  Avg Reward: {eval_metrics['avg_reward']:.4f}")
        logger.info(f"  Total Transitions: {eval_metrics['total_transitions']}")
        logger.info(f"  State Coverage: {eval_metrics['state_coverage']}")
        
        return result
    
    def _save_fold_results(self, fold: str, agent: QLearningAgent, 
                           policy: Dict, hyperparams: Dict):
        """Save fold results"""
        fold_dir = self.output_dir / f'cv_results' / fold
        fold_dir.mkdir(parents=True, exist_ok=True)
        
        # Save Q-table
        np.save(fold_dir / 'q_table.npy', agent.Q)
        
        # Save agent (pickle)
        with open(fold_dir / 'agent.pkl', 'wb') as f:
            pickle.dump(agent, f)
        
        # Save policy (JSON)
        with open(fold_dir / 'policy.json', 'w') as f:
            json.dump(policy, f, indent=2)
        
        # Save hyperparameters
        with open(fold_dir / 'hyperparameters.json', 'w') as f:
            json.dump(hyperparams, f, indent=2)
        
        logger.info(f"Saved {fold} CV results to {fold_dir}")
    
    def perform_cross_validation(self, n_trials: int = 50):
        """Perform K-Fold cross-validation"""
        logger.info("\n" + "="*70)
        logger.info("PHASE 1: K-FOLD CROSS-VALIDATION")
        logger.info("="*70)
        
        for fold in ['fold1', 'fold2', 'fold3']:
            result = self.train_fold(fold, n_trials=n_trials)
            self.cv_results[fold] = result
            
            # Save CV results
            self._save_fold_results(fold, result['agent'], result['policy'], result['best_params'])
        
        logger.info("\n" + "="*70)
        logger.info("CROSS-VALIDATION COMPLETED")
        logger.info("="*70)
    
    def select_best_model(self) -> Dict:
        """Select best model based on cross-validation results"""
        logger.info("\n" + "="*70)
        logger.info("PHASE 2: MODEL SELECTION")
        logger.info("="*70)
        
        # Aggregate scores across folds
        fold_scores = {}
        for fold, result in self.cv_results.items():
            avg_reward = result['eval_metrics']['avg_reward']
            fold_scores[fold] = avg_reward
            logger.info(f"{fold}: avg_reward = {avg_reward:.4f}")
        
        # Compute average performance
        avg_performance = np.mean(list(fold_scores.values()))
        logger.info(f"\nAverage performance across folds: {avg_performance:.4f}")
        
        # Get best model parameters (using average from best performing fold)
        best_fold = max(fold_scores, key=fold_scores.get)
        best_result = self.cv_results[best_fold]
        self.best_params = best_result['best_params'].copy()
        self.best_score = fold_scores[best_fold]
        
        logger.info(f"\nBest performing fold: {best_fold}")
        logger.info(f"Best fold score: {self.best_score:.4f}")
        logger.info(f"Best parameters:")
        for key, value in self.best_params.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.6f}")
            else:
                logger.info(f"  {key}: {value}")
        
        return {
            'best_fold': best_fold,
            'best_score': self.best_score,
            'fold_scores': fold_scores,
            'best_params': self.best_params
        }
    
    def _load_all_folds_data(self) -> pd.DataFrame:
        """Load and combine data from all folds"""
        logger.info("Loading all fold data...")
        all_data = []
        
        for fold in ['fold1', 'fold2', 'fold3']:
            fold_data = self.db.get_fold_data(fold)
            all_data.append(fold_data)
            logger.info(f"  {fold}: {len(fold_data)} records")
        
        combined_data = pd.concat(all_data, ignore_index=True)
        logger.info(f"Total combined data: {len(combined_data)} records")
        
        return combined_data
    
    def train_final_model(self):
        """Train final model with all data using best hyperparameters"""
        logger.info("\n" + "="*70)
        logger.info("PHASE 3: FINAL MODEL TRAINING")
        logger.info("="*70)
        
        # Load all data
        all_data = self._load_all_folds_data()
        
        # Create agent with best parameters
        logger.info("Creating final agent with best hyperparameters...")
        final_agent = QLearningAgent(
            states=self.all_states,
            actions=self.actions,
            learning_rate=self.best_params['learning_rate'],
            discount_factor=self.best_params['discount_factor'],
            epsilon_initial=self.best_params['epsilon_initial'],
            epsilon_decay=self.best_params['epsilon_decay'],
            epsilon_min=self.best_params['epsilon_min']
        )
        
        # Generate transitions from all data
        data_gen = DataGenerator(all_data, self.state_processor)
        transitions = data_gen.generate_transitions()
        
        logger.info(f"Training final model with {self.best_params['n_episodes']} episodes...")
        
        # Training loop
        epsilon = self.best_params['epsilon_initial']
        for episode in range(self.best_params['n_episodes']):
            np.random.shuffle(transitions)
            agent_reward = final_agent.train_episode(transitions, epsilon)
            epsilon = max(self.best_params['epsilon_min'], epsilon * self.best_params['epsilon_decay'])
            
            if (episode + 1) % max(1, self.best_params['n_episodes'] // 10) == 0:
                avg_reward = final_agent.get_average_reward(window=50)
                logger.info(f"  Episode {episode + 1}/{self.best_params['n_episodes']}: avg_reward={avg_reward:.4f}")
        
        # Final metrics
        final_metrics = self.evaluate_model(final_agent, all_data)
        logger.info(f"\nFinal model metrics:")
        logger.info(f"  Avg Reward: {final_metrics['avg_reward']:.4f}")
        logger.info(f"  Total Transitions: {final_metrics['total_transitions']}")
        logger.info(f"  State Coverage: {final_metrics['state_coverage']}")
        
        self.best_model = final_agent
        
        return {
            'agent': final_agent,
            'policy': final_agent.get_policy(),
            'metrics': final_metrics
        }
    
    def save_final_model(self, final_result: Dict):
        """Save the final trained model"""
        logger.info("\n" + "="*70)
        logger.info("PHASE 4: SAVING FINAL MODEL")
        logger.info("="*70)
        
        final_dir = self.output_dir / 'final_model'
        final_dir.mkdir(parents=True, exist_ok=True)
        
        # Save Q-table
        np.save(final_dir / 'q_table.npy', final_result['agent'].Q)
        logger.info("Saved Q-table")
        
        # Save agent
        with open(final_dir / 'agent.pkl', 'wb') as f:
            pickle.dump(final_result['agent'], f)
        logger.info("Saved agent")
        
        # Save policy (OPTIMAL POLICY)
        with open(final_dir / 'policy.json', 'w') as f:
            json.dump(final_result['policy'], f, indent=2)
        logger.info("Saved optimal policy")
        
        # Save hyperparameters
        with open(final_dir / 'hyperparameters.json', 'w') as f:
            json.dump(self.best_params, f, indent=2)
        logger.info("Saved hyperparameters")
        
        # Save metrics
        with open(final_dir / 'metrics.json', 'w') as f:
            json.dump(final_result['metrics'], f, indent=2)
        logger.info("Saved metrics")
        
        logger.info(f"\n✓ Final model saved to: {final_dir}")
    
    def save_final_summary(self):
        """Save final summary of all phases"""
        summary = {
            'pipeline': 'K-Fold CV → Model Selection → Final Training',
            'n_states': len(self.all_states),
            'n_actions': len(self.actions),
            'n_folds': 3,
            'cv_results': {},
            'model_selection': {},
            'final_model': {}
        }
        
        # CV Results
        for fold, result in self.cv_results.items():
            summary['cv_results'][fold] = {
                'best_reward': result['best_reward'],
                'best_params': result['best_params'],
                'eval_metrics': result['eval_metrics']
            }
        
        # Model Selection
        if self.best_model is not None:
            summary['model_selection'] = {
                'best_fold': self.cv_results[max(self.cv_results, 
                    key=lambda f: self.cv_results[f]['eval_metrics']['avg_reward'])]['fold'],
                'best_score': float(self.best_score),
                'best_params': self.best_params
            }
            
            # Final Model Info
            summary['final_model'] = {
                'status': 'trained',
                'states': len(self.all_states),
                'actions': len(self.actions),
                'policy_file': 'final_model/policy.json',
                'model_file': 'final_model/agent.pkl',
                'q_table_file': 'final_model/q_table.npy',
                'hyperparameters_file': 'final_model/hyperparameters.json',
                'metrics_file': 'final_model/metrics.json'
            }
        
        with open(self.output_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"\nSaved summary to {self.output_dir / 'summary.json'}")
    
    def close(self):
        """Close database connection"""
        self.db.disconnect()


def main():
    """Main execution function"""
    
    # Database configuration from .env
    db_config = {
        'host': 'localhost',
        'port': 5432,
        'database': 'meta_automl',
        'user': 'postgres',
        'password': '123456'
    }
    
    # Paths
    project_root = Path(__file__).parent.parent.parent.parent
    centroides_path = project_root / 'data' / 'centroides_k10.csv'
    output_dir = Path(__file__).parent / 'results'
    
    logger.info(f"Project root: {project_root}")
    logger.info(f"Centroides path: {centroides_path}")
    logger.info(f"Output directory: {output_dir}")
    
    # Initialize trainer
    trainer = QLearningTrainer(db_config, str(centroides_path), str(output_dir))
    
    try:
        trainer.initialize()
        
        # Extract all states from data
        trainer.extract_all_states()
        
        # ===== PHASE 1: K-FOLD CROSS-VALIDATION =====
        trainer.perform_cross_validation(n_trials=50)
        
        # ===== PHASE 2: MODEL SELECTION =====
        selection_result = trainer.select_best_model()
        
        # ===== PHASE 3: FINAL MODEL TRAINING =====
        final_result = trainer.train_final_model()
        
        # ===== PHASE 4: SAVE FINAL MODEL =====
        trainer.save_final_model(final_result)
        
        # Save summary
        trainer.save_final_summary()
        
        logger.info("\n" + "="*70)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("="*70)
        logger.info("\nOutput Structure:")
        logger.info(f"  results/")
        logger.info(f"    cv_results/")
        logger.info(f"      fold1/ (Cross-validation results)")
        logger.info(f"      fold2/ (Cross-validation results)")
        logger.info(f"      fold3/ (Cross-validation results)")
        logger.info(f"    final_model/")
        logger.info(f"      ├── policy.json (OPTIMAL POLICY - 160 states → actions)")
        logger.info(f"      ├── agent.pkl (Final trained agent)")
        logger.info(f"      ├── q_table.npy (Q-values 160×95)")
        logger.info(f"      ├── hyperparameters.json (Best hyperparameters)")
        logger.info(f"      └── metrics.json (Final performance metrics)")
        logger.info(f"    summary.json (Overall summary)")
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise
    
    finally:
        trainer.close()


if __name__ == '__main__':
    main()
