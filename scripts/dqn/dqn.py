import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from typing import Tuple, List, Dict, Optional
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import psycopg2
from psycopg2.extras import execute_values
import psycopg2.extensions

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.model_selection import KFold

# ============================================================================
# CUDA OPTIMIZATION CONFIGURATION
# ============================================================================

# Enable CUDA optimizations for better GPU utilization
if torch.cuda.is_available():
    # Enable cuDNN auto-tuner to find optimal algorithms for GPU operations
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    
    # Enable TF32 precision for matrix multiplications on Ampere+ GPUs
    # This provides 3-5x speedup with minimal accuracy loss
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Optimize memory allocation strategy
    torch.cuda.empty_cache()
    
    print("✓ CUDA optimizations enabled")

# ============================================================================
# CONFIGURATION
# ============================================================================

DB_CONFIG = {
    'host': 'aws-1-us-east-1.pooler.supabase.com',
    'port': 5432,
    'database': 'postgres',
    'user': 'postgres.vplffrljoikzrypkvtys',
    'password': 'yUde0ru4iTIBAD7b'
}

# Determine device (CUDA or CPU)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# Paths
MODEL_SAVE_DIR = 'models'
PLOTS_SAVE_DIR = 'plots'
ARTIFACTS_DIR = 'artifacts'

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(PLOTS_SAVE_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# ============================================================================
# DATABASE UTILITIES
# ============================================================================

class DatabaseConnection:
    """Manages PostgreSQL connection and data retrieval."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.conn = None
        self.connect()
    
    def connect(self):
        """Establish connection to PostgreSQL."""
        try:
            self.conn = psycopg2.connect(**self.config)
            print(f"✓ Connected to PostgreSQL: {self.config['database']}")
        except Exception as e:
            print(f"✗ Failed to connect to PostgreSQL: {e}")
            raise
    
    def get_actions(self) -> List[str]:
        """Retrieve all unique actions from database."""
        try:
            query = """
            SELECT DISTINCT pf.accion 
            FROM pipelines_folds pf
            ORDER BY pf.accion ASC 
            """
            df = pd.read_sql(query, self.conn)
            actions = df['accion'].tolist()
            print(f"✓ Retrieved {len(actions)} unique actions")
            return actions
        except Exception as e:
            print(f"✗ Failed to retrieve actions: {e}")
            raise
    
    def get_fold_data(self, fold: str) -> pd.DataFrame:
        """Retrieve data for a specific fold."""
        try:
            query = f"""
            SELECT 
                estado_actual,
                accion,
                estado_siguiente,
                recompensa
            FROM pipelines_folds pf
            WHERE pf.fold = '{fold}'
            ORDER BY RANDOM()
            """
            df = pd.read_sql(query, self.conn)
            print(f"✓ Retrieved {len(df)} samples from {fold}")
            return df
        except Exception as e:
            print(f"✗ Failed to retrieve fold data for {fold}: {e}")
            raise
    
    def get_all_data(self) -> pd.DataFrame:
        """Retrieve all data for final training."""
        try:
            query = """
            SELECT 
                estado_actual,
                accion,
                estado_siguiente,
                recompensa
            FROM pipelines_folds pf
            ORDER BY RANDOM()
            """
            df = pd.read_sql(query, self.conn)
            print(f"✓ Retrieved {len(df)} samples from all folds")
            return df
        except Exception as e:
            print(f"✗ Failed to retrieve all data: {e}")
            raise
    
    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            print("✓ Database connection closed")

# ============================================================================
# DATA PROCESSING UTILITIES
# ============================================================================

def parse_vector(vector_str: str) -> np.ndarray:
    """Parse PostgreSQL VECTOR(280) to numpy array."""
    if vector_str is None:
        return None
    
    # Remove brackets and split by comma
    vector_str = str(vector_str).strip('[]')
    vector = np.array([float(x) for x in vector_str.split(',')])
    return vector

def create_action_mapping(actions: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create bidirectional action mapping."""
    action_to_idx = {action: idx for idx, action in enumerate(actions)}
    idx_to_action = {idx: action for action, idx in action_to_idx.items()}
    
    print(f"✓ Created action mapping with {len(action_to_idx)} actions")
    return action_to_idx, idx_to_action

def process_dataframe(df: pd.DataFrame, action_to_idx: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert dataframe to numpy arrays suitable for training."""
    
    # Parse states
    states = np.array([parse_vector(s) for s in df['estado_actual'].values])
    
    # Parse actions
    actions = np.array([action_to_idx[a] for a in df['accion'].values])
    
    # Parse next states (handle None for terminal states)
    next_states = []
    is_terminal = []
    for s in df['estado_siguiente'].values:
        if pd.isna(s) or s is None:
            next_states.append(np.zeros(280))
            is_terminal.append(True)
        else:
            next_states.append(parse_vector(s))
            is_terminal.append(False)
    
    next_states = np.array(next_states)
    is_terminal = np.array(is_terminal, dtype=bool)
    
    # Parse rewards
    rewards = df['recompensa'].values.astype(np.float32)
    
    print(f"✓ Processed {len(df)} samples")
    print(f"  - Terminal states: {np.sum(is_terminal)}")
    print(f"  - Non-terminal states: {np.sum(~is_terminal)}")
    
    return states, actions, next_states, rewards, is_terminal

# ============================================================================
# NEURAL NETWORK MODEL
# ============================================================================

class DQN(nn.Module):
    """Deep Q-Network with configurable architecture."""
    
    def __init__(self, input_size: int = 280, output_size: int = 95, 
                 hidden_layers: List[int] = None):
        super().__init__()
        
        if hidden_layers is None:
            hidden_layers = [1024, 1024, 512, 256]
        
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_layers = hidden_layers
        
        # Build network
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

# ============================================================================
# TRAINING UTILITIES
# ============================================================================

class OfflineDQNTrainer:
    """Trainer for offline DQN with validation."""
    
    def __init__(self, device: torch.device = DEVICE):
        self.device = device
        # Initialize gradient scaler for mixed precision training
        self.scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
    
    def train_epoch(self, model: nn.Module, optimizer: optim.Optimizer, 
                    train_loader: DataLoader, loss_fn, gamma: float) -> float:
        """Train for one epoch with Automatic Mixed Precision."""
        model.train()
        total_loss = 0.0
        
        for states, actions, next_states, rewards, terminals in train_loader:
            # Transfer data to GPU with non_blocking=True to enable async operations
            states = states.to(self.device, non_blocking=True)
            actions = actions.to(self.device, non_blocking=True)
            next_states = next_states.to(self.device, non_blocking=True)
            rewards = rewards.to(self.device, non_blocking=True)
            terminals = terminals.to(self.device, non_blocking=True)
            
            # Use autocast for mixed precision (safe with SmoothL1Loss)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                # Current Q-values
                current_q = model(states)
                current_q = current_q.gather(1, actions.unsqueeze(1)).squeeze(1)
                
                # Target Q-values (no gradients needed)
                with torch.no_grad():
                    max_next_q = model(next_states).max(1)[0]
                    target_q = rewards + (1 - terminals.float()) * gamma * max_next_q
                
                # Compute loss
                loss = loss_fn(current_q, target_q)
            
            optimizer.zero_grad()
            
            # Backward pass with gradient scaling
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                # Clip gradients to prevent overflow
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, model: nn.Module, val_loader: DataLoader, 
                 loss_fn, gamma: float) -> float:
        """Validate model with mixed precision."""
        model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for states, actions, next_states, rewards, terminals in val_loader:
                # Transfer data to GPU with non_blocking=True for async operations
                states = states.to(self.device, non_blocking=True)
                actions = actions.to(self.device, non_blocking=True)
                next_states = next_states.to(self.device, non_blocking=True)
                rewards = rewards.to(self.device, non_blocking=True)
                terminals = terminals.to(self.device, non_blocking=True)
                
                # Use autocast for mixed precision (no gradients in validation)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    # Current Q-values
                    current_q = model(states)
                    current_q = current_q.gather(1, actions.unsqueeze(1)).squeeze(1)
                    
                    # Target Q-values
                    max_next_q = model(next_states).max(1)[0]
                    target_q = rewards + (1 - terminals.float()) * gamma * max_next_q
                    
                    # Compute loss
                    loss = loss_fn(current_q, target_q)
                    total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def train(self, model: nn.Module, train_loader: DataLoader, 
              val_loader: DataLoader, learning_rate: float, gamma: float,
              weight_decay: float, epochs: int = 100) -> Tuple[List[float], List[float]]:
        """Full training loop."""
        
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, 
                               weight_decay=weight_decay)
        loss_fn = nn.SmoothL1Loss()  # Huber Loss
        
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Reset scaler for each epoch if using mixed precision
            if self.scaler is not None:
                self.scaler = torch.cuda.amp.GradScaler()
            
            train_loss = self.train_epoch(model, optimizer, train_loader, loss_fn, gamma)
            val_loss = self.validate(model, val_loader, loss_fn, gamma)
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= 20:
                print(f"  Early stopping at epoch {epoch+1}")
                break
        
        return train_losses, val_losses

# ============================================================================
# BAYESIAN OPTIMIZATION
# ============================================================================

class BayesianOptimization:
    """Bayesian Optimization using Optuna."""
    
    def __init__(self, states: np.ndarray, actions: np.ndarray, 
                 next_states: np.ndarray, rewards: np.ndarray, 
                 terminals: np.ndarray, n_splits: int = 3, device: torch.device = DEVICE):
        
        # Keep data on CPU for efficient pin_memory in DataLoader
        self.states = torch.FloatTensor(states)
        self.actions = torch.LongTensor(actions)
        self.next_states = torch.FloatTensor(next_states)
        self.rewards = torch.FloatTensor(rewards)
        self.terminals = torch.BoolTensor(terminals)
        
        self.n_splits = n_splits
        self.device = device
        self.trainer = OfflineDQNTrainer(device=device)
        self.trial_results = defaultdict(list)
        
        # Create k-fold splits
        self.kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        self.fold_indices = list(self.kf.split(np.arange(len(self.states))))
        
        print(f"✓ Created {n_splits}-fold splits for Bayesian Optimization")
    
    def objective(self, trial: optuna.Trial) -> float:
        """Objective function for Optuna."""
        
        # Suggest hyperparameters with optimized ranges for GPU utilization
        learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
        gamma = trial.suggest_float('gamma', 0.8, 0.99)
        # Optimized batch size range based on profiling (512-2048 is better than 1024-16384)
        mini_batch_size = trial.suggest_int('mini_batch_size', 512, 2048, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
        
        # Suggest hidden layers architecture
        n_layers = trial.suggest_int('n_layers', 1, 3)
        hidden_layers = []
        for i in range(n_layers):
            hidden_size = trial.suggest_int(f'hidden_size_{i}', 64, 512, log=True)
            hidden_layers.append(hidden_size)
        
        trial.set_user_attr('learning_rate', learning_rate)
        trial.set_user_attr('gamma', gamma)
        trial.set_user_attr('mini_batch_size', mini_batch_size)
        trial.set_user_attr('weight_decay', weight_decay)
        trial.set_user_attr('hidden_layers', hidden_layers)
        
        fold_val_losses = []
        start_time = datetime.now()
        
        # K-Fold validation
        for fold_idx, (train_idx, val_idx) in enumerate(self.fold_indices):
            # Create datasets (NOTE: tensors remain on CPU for pin_memory to work)
            train_dataset = TensorDataset(
                self.states[train_idx].cpu(),
                self.actions[train_idx].cpu(),
                self.next_states[train_idx].cpu(),
                self.rewards[train_idx].cpu(),
                self.terminals[train_idx].cpu()
            )
            val_dataset = TensorDataset(
                self.states[val_idx].cpu(),
                self.actions[val_idx].cpu(),
                self.next_states[val_idx].cpu(),
                self.rewards[val_idx].cpu(),
                self.terminals[val_idx].cpu()
            )
            
            # Enable pin_memory for efficient GPU data transfer
            pin_memory = torch.cuda.is_available()
            # Use num_workers to parallelize data loading while GPU computes
            num_workers = min(4, len(os.sched_getaffinity(0)) // 2) if hasattr(os, 'sched_getaffinity') else 2
            train_loader = DataLoader(train_dataset, batch_size=mini_batch_size, 
                                     shuffle=True, pin_memory=pin_memory, num_workers=num_workers)
            val_loader = DataLoader(val_dataset, batch_size=mini_batch_size,
                                   pin_memory=pin_memory, num_workers=num_workers)
            
            # Create and train model
            model = DQN(input_size=280, output_size=95, hidden_layers=hidden_layers).to(self.device)
            
            train_losses, val_losses = self.trainer.train(
                model, train_loader, val_loader,
                learning_rate=learning_rate,
                gamma=gamma,
                weight_decay=weight_decay,
                epochs=100
            )
            
            best_val_loss = min(val_losses)
            fold_val_losses.append(best_val_loss)
            
            # Pruning
            trial.report(best_val_loss, fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()
            
            # Calculate time remaining
            elapsed = datetime.now() - start_time
            remaining_folds = self.n_splits - fold_idx - 1
            estimated_remaining = elapsed * remaining_folds
            
            print(f"  [Trial {trial.number + 1}] Fold {fold_idx + 1}/{self.n_splits} - "
                  f"Val Loss: {best_val_loss:.4f} - "
                  f"ETA: {estimated_remaining}")
        
        # Return mean validation loss
        mean_val_loss = np.mean(fold_val_losses)
        self.trial_results[trial.number] = {
            'mean_val_loss': mean_val_loss,
            'fold_losses': fold_val_losses,
            'hyperparams': {
                'learning_rate': learning_rate,
                'gamma': gamma,
                'mini_batch_size': mini_batch_size,
                'weight_decay': weight_decay,
                'hidden_layers': hidden_layers
            }
        }
        
        return mean_val_loss
    
    def optimize(self, n_trials: int = 30) -> Tuple[Dict, optuna.Study]:
        """Run Bayesian Optimization."""
        
        sampler = TPESampler(seed=42)
        pruner = MedianPruner()
        
        study = optuna.create_study(sampler=sampler, pruner=pruner, direction='minimize')
        
        print(f"\n{'='*80}")
        print("Starting Bayesian Optimization with Optuna")
        print(f"{'='*80}\n")
        
        study.optimize(self.objective, n_trials=n_trials, show_progress_bar=True)
        
        best_trial = study.best_trial
        best_params = best_trial.params
        
        print(f"\n{'='*80}")
        print("Optimization Complete!")
        print(f"{'='*80}")
        print(f"Best Trial: {best_trial.number}")
        print(f"Best Validation Loss: {best_trial.value:.4f}")
        print("\nBest Hyperparameters:")
        for key, value in best_params.items():
            print(f"  {key}: {value}")
        
        return self.trial_results, study

# ============================================================================
# FINAL TRAINING & MODEL SAVING
# ============================================================================

def train_final_model(states: np.ndarray, actions: np.ndarray,
                      next_states: np.ndarray, rewards: np.ndarray,
                      terminals: np.ndarray, best_params: Dict,
                      device: torch.device = DEVICE) -> Tuple[nn.Module, List[float]]:
    """Train final model with best hyperparameters on all data."""
    
    # Convert to tensors (KEEP ON CPU for pin_memory to work efficiently)
    states_tensor = torch.FloatTensor(states)
    actions_tensor = torch.LongTensor(actions)
    next_states_tensor = torch.FloatTensor(next_states)
    rewards_tensor = torch.FloatTensor(rewards)
    terminals_tensor = torch.BoolTensor(terminals)
    
    # Create dataset and loader with pin_memory enabled
    dataset = TensorDataset(states_tensor, actions_tensor, next_states_tensor, 
                           rewards_tensor, terminals_tensor)
    pin_memory = torch.cuda.is_available()
    # Use num_workers to parallelize data loading while GPU computes
    num_workers = min(4, len(os.sched_getaffinity(0)) // 2) if hasattr(os, 'sched_getaffinity') else 2
    loader = DataLoader(dataset, batch_size=best_params['mini_batch_size'], 
                       shuffle=True, pin_memory=pin_memory, num_workers=num_workers)
    
    # Create model
    model = DQN(input_size=280, output_size=95, 
                hidden_layers=best_params['hidden_layers']).to(device)
    
    # Train
    trainer = OfflineDQNTrainer(device=device)
    train_losses, _ = trainer.train(
        model, loader, loader,
        learning_rate=best_params['learning_rate'],
        gamma=best_params['gamma'],
        weight_decay=best_params['weight_decay'],
        epochs=200
    )
    
    return model, train_losses

# ============================================================================
# PLOTTING & VISUALIZATION
# ============================================================================

def plot_optimization_results(trial_results: Dict, study: optuna.Study):
    """Plot optimization results."""
    
    trial_numbers = sorted(trial_results.keys())
    val_losses = [trial_results[t]['mean_val_loss'] for t in trial_numbers]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Validation Loss per Trial
    axes[0, 0].plot(trial_numbers, val_losses, 'b-o', linewidth=2, markersize=6)
    axes[0, 0].set_xlabel('Trial Number')
    axes[0, 0].set_ylabel('Validation Loss')
    axes[0, 0].set_title('Validation Loss across Trials')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Fold-wise Loss
    axes[0, 1].boxplot([trial_results[t]['fold_losses'] for t in trial_numbers])
    axes[0, 1].set_xlabel('Trial Number')
    axes[0, 1].set_ylabel('Fold Loss')
    axes[0, 1].set_title('Distribution of Fold Losses')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Learning Rate vs Validation Loss
    lrs = [trial_results[t]['hyperparams']['learning_rate'] for t in trial_numbers]
    axes[1, 0].scatter(lrs, val_losses, s=100, alpha=0.6)
    axes[1, 0].set_xlabel('Learning Rate')
    axes[1, 0].set_ylabel('Validation Loss')
    axes[1, 0].set_xscale('log')
    axes[1, 0].set_title('Learning Rate vs Validation Loss')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Best Loss over Trials
    best_losses = []
    best_so_far = float('inf')
    for t in trial_numbers:
        if trial_results[t]['mean_val_loss'] < best_so_far:
            best_so_far = trial_results[t]['mean_val_loss']
        best_losses.append(best_so_far)
    
    axes[1, 1].plot(trial_numbers, best_losses, 'g-o', linewidth=2, markersize=6)
    axes[1, 1].set_xlabel('Trial Number')
    axes[1, 1].set_ylabel('Best Loss Found')
    axes[1, 1].set_title('Best Validation Loss (Cumulative)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f'{PLOTS_SAVE_DIR}/optimization_results_{timestamp}.png', dpi=300)
    print(f"✓ Saved optimization results plot: optimization_results_{timestamp}.png")
    plt.close()

def plot_final_training(train_losses: List[float]):
    """Plot final model training."""
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(train_losses, 'b-', linewidth=2, label='Training Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Final Model Training - Loss per Epoch')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f'{PLOTS_SAVE_DIR}/final_training_{timestamp}.png', dpi=300)
    print(f"✓ Saved final training plot: final_training_{timestamp}.png")
    plt.close()

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline."""
    
    print("\n" + "="*80)
    print("Offline DQN with Bayesian Optimization")
    print("="*80 + "\n")
    
    # Step 1: Connect to database and retrieve data
    print("Step 1: Connecting to Database...")
    print("-" * 80)
    db = DatabaseConnection(DB_CONFIG)
    
    # Step 2: Get actions and create mapping
    print("\nStep 2: Creating Action Mapping...")
    print("-" * 80)
    actions = db.get_actions()
    action_to_idx, idx_to_action = create_action_mapping(actions)
    
    # Save action mapping
    action_mapping = {
        'action_to_idx': action_to_idx,
        'idx_to_action': {str(k): v for k, v in idx_to_action.items()}
    }
    with open(f'{ARTIFACTS_DIR}/action_mapping.json', 'w') as f:
        json.dump(action_mapping, f, indent=2)
    print(f"✓ Saved action mapping to action_mapping.json")
    
    # Step 3: Load all data for optimization
    print("\nStep 3: Loading Data for Bayesian Optimization...")
    print("-" * 80)
    
    # Combine all folds for optimization
    df_fold1 = db.get_fold_data('fold1')
    df_fold2 = db.get_fold_data('fold2')
    df_fold3 = db.get_fold_data('fold3')
    
    df_all = pd.concat([df_fold1, df_fold2, df_fold3], ignore_index=True)
    states, actions_arr, next_states, rewards, terminals = process_dataframe(df_all, action_to_idx)
    
    # Step 4: Bayesian Optimization
    print("\nStep 4: Bayesian Optimization with K-Fold Validation...")
    print("-" * 80)
    
    bayopt = BayesianOptimization(states, actions_arr, next_states, rewards, terminals,
                                   n_splits=3, device=DEVICE)
    trial_results, study = bayopt.optimize(n_trials=2)
    
    # Step 5: Get best hyperparameters
    best_trial = study.best_trial
    best_params = best_trial.params
    
    print("\n" + "="*80)
    print("Extracting Best Hyperparameters")
    print("="*80)
    print(f"Best Trial Value (Validation Loss): {best_trial.value:.4f}")
    print(f"Best Trial Number: {best_trial.number}\n")
    
    # Reconstruct hidden_layers from n_layers and hidden_size_* parameters
    n_layers = best_params['n_layers']
    hidden_layers = []
    for i in range(n_layers):
        hidden_size = best_params.get(f'hidden_size_{i}', 256)
        hidden_layers.append(hidden_size)
    
    best_hyperparams = {
        'learning_rate': best_params['learning_rate'],
        'gamma': best_params['gamma'],
        'mini_batch_size': best_params['mini_batch_size'],
        'weight_decay': best_params['weight_decay'],
        'hidden_layers': hidden_layers
    }
    
    for key, value in best_hyperparams.items():
        print(f"{key}: {value}")
    
    # Save best hyperparameters
    with open(f'{ARTIFACTS_DIR}/best_hyperparameters.json', 'w') as f:
        json.dump(best_hyperparams, f, indent=2)
    print(f"\n✓ Saved best hyperparameters to best_hyperparameters.json")
    
    # Step 6: Train final model with best hyperparameters on all data
    print("\n" + "="*80)
    print("Training Final Model with Best Hyperparameters")
    print("="*80 + "\n")
    
    final_model, final_train_losses = train_final_model(
        states, actions_arr, next_states, rewards, terminals,
        best_hyperparams, device=DEVICE
    )
    
    # Step 7: Save final model
    print("\nStep 7: Saving Final Model...")
    print("-" * 80)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f'{MODEL_SAVE_DIR}/dqn_model_{timestamp}.pt'
    torch.save(final_model.state_dict(), model_path)
    print(f"✓ Saved final model to {model_path}")
    
    # Save model architecture info
    model_info = {
        'input_size': 280,
        'output_size': 95,
        'hidden_layers': hidden_layers,
        'best_validation_loss': float(best_trial.value),
        'training_timestamp': timestamp
    }
    
    with open(f'{ARTIFACTS_DIR}/model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    print(f"✓ Saved model info to model_info.json")
    
    # Step 8: Generate plots
    print("\nStep 8: Generating Plots...")
    print("-" * 80)
    
    plot_optimization_results(trial_results, study)
    plot_final_training(final_train_losses)
    
    # Step 9: Summary
    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)
    print(f"\nArtifacts saved in '{ARTIFACTS_DIR}/' directory:")
    print(f"  - action_mapping.json: Bidirectional action index mapping")
    print(f"  - best_hyperparameters.json: Optimal hyperparameters found")
    print(f"  - model_info.json: Final model metadata")
    print(f"\nModel saved in '{MODEL_SAVE_DIR}/' directory:")
    print(f"  - {model_path}: Final trained DQN model")
    print(f"\nPlots saved in '{PLOTS_SAVE_DIR}/' directory:")
    print(f"  - optimization_results_*.png: Bayesian Optimization analysis")
    print(f"  - final_training_*.png: Final model training curves")
    
    # Close database connection
    db.close()

if __name__ == '__main__':
    main()
