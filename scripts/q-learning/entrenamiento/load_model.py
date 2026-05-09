"""
Load and use trained Q-Learning models
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, Optional


class TrainedModel:
    """Wrapper for loaded trained models"""
    
    def __init__(self, fold_dir: Path):
        """Load all model components from a fold directory"""
        self.fold_dir = Path(fold_dir)
        self.fold_name = fold_dir.name
        
        # Load components
        self.q_table = np.load(self.fold_dir / 'q_table.npy')
        
        with open(self.fold_dir / 'agent.pkl', 'rb') as f:
            self.agent = pickle.load(f)
        
        with open(self.fold_dir / 'policy.json', 'r') as f:
            self.policy = json.load(f)
        
        with open(self.fold_dir / 'hyperparameters.json', 'r') as f:
            self.hyperparameters = json.load(f)
    
    def get_best_action(self, state: str) -> Optional[Dict]:
        """Get best action for a state"""
        if state not in self.policy:
            return None
        return self.policy[state]
    
    def get_q_value(self, state: str, action: str) -> Optional[float]:
        """Get Q-value for state-action pair"""
        if state not in self.policy:
            return None
        
        state_policy = self.policy[state]
        if state_policy['action'] == action:
            return state_policy['q_value']
        
        # If not the best action, search in Q-table
        state_idx = self.agent.get_state_idx(state)
        action_idx = self.agent.get_action_idx(action)
        
        if state_idx is not None and action_idx is not None:
            return float(self.q_table[state_idx, action_idx])
        
        return None
    
    def get_all_actions_for_state(self, state: str) -> Optional[Dict]:
        """Get Q-values for all possible actions in a state"""
        state_idx = self.agent.get_state_idx(state)
        if state_idx is None:
            return None
        
        q_values = {}
        for action_idx, action in enumerate(self.agent.actions):
            q_value = float(self.q_table[state_idx, action_idx])
            q_values[action] = q_value
        
        return q_values
    
    def get_top_actions(self, state: str, top_k: int = 5) -> Optional[Dict]:
        """Get top-k actions for a state by Q-value"""
        all_actions = self.get_all_actions_for_state(state)
        if all_actions is None:
            return None
        
        sorted_actions = sorted(all_actions.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_actions[:top_k])
    
    def print_info(self):
        """Print model information"""
        print(f"\nModel: {self.fold_name}")
        print(f"States: {len(self.policy)}")
        print(f"Actions: {len(self.agent.actions)}")
        print(f"Q-Table Shape: {self.q_table.shape}")
        print(f"Hyperparameters:")
        for key, value in self.hyperparameters.items():
            print(f"  {key}: {value}")


class ModelEnsemble:
    """Ensemble of models from all folds"""
    
    def __init__(self, results_dir: Path):
        """Load models from all folds"""
        self.results_dir = Path(results_dir)
        self.models = {}
        
        for fold in ['fold1', 'fold2', 'fold3']:
            fold_dir = self.results_dir / fold
            if fold_dir.exists():
                self.models[fold] = TrainedModel(fold_dir)
    
    def get_consensus_action(self, state: str) -> Optional[str]:
        """Get action that appears most frequently across folds"""
        actions = []
        for model in self.models.values():
            action_info = model.get_best_action(state)
            if action_info:
                actions.append(action_info['action'])
        
        if not actions:
            return None
        
        # Return most common action
        from collections import Counter
        counter = Counter(actions)
        return counter.most_common(1)[0][0]
    
    def get_ensemble_q_value(self, state: str) -> Optional[float]:
        """Get average Q-value across folds"""
        q_values = []
        for model in self.models.values():
            action_info = model.get_best_action(state)
            if action_info:
                q_values.append(action_info['q_value'])
        
        if not q_values:
            return None
        
        return np.mean(q_values)
    
    def get_all_recommendations(self, state: str) -> Dict:
        """Get recommendations from all folds"""
        recommendations = {}
        for fold_name, model in self.models.items():
            action_info = model.get_best_action(state)
            if action_info:
                recommendations[fold_name] = action_info
        
        return recommendations
    
    def print_summary(self):
        """Print ensemble summary"""
        print("\n" + "="*60)
        print("ENSEMBLE SUMMARY")
        print("="*60)
        for fold_name, model in self.models.items():
            model.print_info()


def demo_usage(results_dir: str = None):
    """Demonstrate model usage"""
    
    if results_dir is None:
        results_dir = Path(__file__).parent / 'results'
    
    results_dir = Path(results_dir)
    
    print("\n" + "="*60)
    print("TRAINED MODEL USAGE EXAMPLE")
    print("="*60)
    
    # Load ensemble
    ensemble = ModelEnsemble(results_dir)
    ensemble.print_summary()
    
    # Example states
    example_states = [
        'cluster0_fase0',
        'cluster0_fase5',
        'cluster1_fase0',
        'cluster5_fase10',
        'cluster9_fase15'
    ]
    
    print("\n" + "-"*60)
    print("EXAMPLE PREDICTIONS")
    print("-"*60)
    
    for state in example_states:
        print(f"\nState: {state}")
        
        # Get consensus action
        consensus_action = ensemble.get_consensus_action(state)
        if consensus_action:
            print(f"  Consensus Action: {consensus_action}")
        
        # Get ensemble Q-value
        ensemble_q = ensemble.get_ensemble_q_value(state)
        if ensemble_q:
            print(f"  Ensemble Q-Value: {ensemble_q:.6f}")
        
        # Get all recommendations
        recommendations = ensemble.get_all_recommendations(state)
        if recommendations:
            print(f"  All Recommendations:")
            for fold, action_info in recommendations.items():
                print(f"    {fold}: {action_info['action']} (Q={action_info['q_value']:.6f})")
    
    # Single fold example
    print("\n" + "-"*60)
    print("SINGLE FOLD DETAILED EXAMPLE")
    print("-"*60)
    
    model = ensemble.models['fold1']
    state = 'cluster0_fase0'
    
    print(f"\nState: {state}")
    print(f"Best Action: {model.policy[state]['action']}")
    print(f"Best Q-Value: {model.policy[state]['q_value']:.6f}")
    
    print(f"\nTop 5 Actions:")
    top_actions = model.get_top_actions(state, top_k=5)
    for i, (action, q_value) in enumerate(top_actions.items(), 1):
        print(f"  {i}. {action}: {q_value:.6f}")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        results_dir = sys.argv[1]
    else:
        results_dir = None
    
    demo_usage(results_dir)
