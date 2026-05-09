"""
Validation and testing utilities for Q-Learning training
"""

import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple


class PolicyAnalyzer:
    """Analyzes trained policies"""
    
    @staticmethod
    def load_policy(policy_path: str) -> Dict:
        """Load policy from JSON file"""
        with open(policy_path, 'r') as f:
            return json.load(f)
    
    @staticmethod
    def load_agent(agent_path: str):
        """Load agent from pickle file"""
        with open(agent_path, 'rb') as f:
            return pickle.load(f)
    
    @staticmethod
    def load_q_table(q_table_path: str) -> np.ndarray:
        """Load Q-table from npy file"""
        return np.load(q_table_path)
    
    @staticmethod
    def analyze_policy_diversity(policies: Dict[str, Dict]) -> Dict:
        """Analyze diversity of policies across folds"""
        all_states = set()
        for policy in policies.values():
            all_states.update(policy.keys())
        
        action_counts = {}
        state_agreements = {}
        
        for state in all_states:
            actions = []
            q_values = []
            for fold_policy in policies.values():
                if state in fold_policy:
                    actions.append(fold_policy[state]['action'])
                    q_values.append(fold_policy[state]['q_value'])
            
            if actions:
                action_counts[state] = {
                    'actions': actions,
                    'unique_actions': len(set(actions)),
                    'agreement': sum(1 for a in actions if a == actions[0]) / len(actions),
                    'avg_q_value': np.mean(q_values),
                    'std_q_value': np.std(q_values)
                }
        
        # Summary statistics
        total_states = len(state_agreements)
        agreement_values = [v['agreement'] for v in action_counts.values()]
        
        summary = {
            'total_states': total_states,
            'avg_agreement': np.mean(agreement_values),
            'min_agreement': np.min(agreement_values),
            'max_agreement': np.max(agreement_values),
            'std_agreement': np.std(agreement_values),
            'perfect_agreement_states': sum(1 for v in agreement_values if v == 1.0),
            'diversity_score': 1 - np.mean(agreement_values)  # Higher = more diverse
        }
        
        return {
            'state_analysis': action_counts,
            'summary': summary
        }
    
    @staticmethod
    def compare_q_tables(q_table1: np.ndarray, q_table2: np.ndarray) -> Dict:
        """Compare two Q-tables"""
        return {
            'shape_match': q_table1.shape == q_table2.shape,
            'mean_diff': np.mean(np.abs(q_table1 - q_table2)),
            'max_diff': np.max(np.abs(q_table1 - q_table2)),
            'correlation': np.corrcoef(q_table1.flatten(), q_table2.flatten())[0, 1]
        }
    
    @staticmethod
    def extract_state_action_statistics(policy: Dict) -> Dict:
        """Extract statistics from policy"""
        actions = [p['action'] for p in policy.values()]
        q_values = [p['q_value'] for p in policy.values()]
        
        return {
            'n_states': len(policy),
            'n_unique_actions': len(set(actions)),
            'action_distribution': pd.Series(actions).value_counts().to_dict(),
            'q_value_stats': {
                'mean': float(np.mean(q_values)),
                'std': float(np.std(q_values)),
                'min': float(np.min(q_values)),
                'max': float(np.max(q_values)),
                'median': float(np.median(q_values))
            }
        }


class ValidationUtils:
    """Utility functions for validation"""
    
    @staticmethod
    def validate_policy_format(policy: Dict) -> Tuple[bool, List[str]]:
        """Validate policy format"""
        errors = []
        
        if not isinstance(policy, dict):
            errors.append("Policy must be a dictionary")
            return False, errors
        
        for state, state_policy in policy.items():
            if not isinstance(state, str):
                errors.append(f"State key must be string, got {type(state)}")
            
            if not isinstance(state_policy, dict):
                errors.append(f"State policy must be dict for state {state}")
            
            if 'action' not in state_policy:
                errors.append(f"Missing 'action' for state {state}")
            
            if 'q_value' not in state_policy:
                errors.append(f"Missing 'q_value' for state {state}")
            
            if not isinstance(state_policy['q_value'], (int, float)):
                errors.append(f"Q-value must be numeric for state {state}")
        
        return len(errors) == 0, errors
    
    @staticmethod
    def validate_results_structure(results_dir: str) -> Tuple[bool, Dict]:
        """Validate results directory structure"""
        results_path = Path(results_dir)
        issues = {}
        
        required_folds = {'fold1', 'fold2', 'fold3'}
        required_files = {'q_table.npy', 'agent.pkl', 'policy.json', 'hyperparameters.json'}
        summary_file = results_path / 'summary.json'
        
        # Check fold directories
        for fold in required_folds:
            fold_dir = results_path / fold
            if not fold_dir.exists():
                issues[fold] = f"Missing fold directory: {fold}"
            else:
                missing_files = required_files - set(f.name for f in fold_dir.iterdir())
                if missing_files:
                    issues[fold] = f"Missing files: {missing_files}"
        
        # Check summary
        if not summary_file.exists():
            issues['summary'] = "Missing summary.json"
        
        is_valid = len(issues) == 0
        return is_valid, issues
    
    @staticmethod
    def generate_validation_report(results_dir: str) -> Dict:
        """Generate comprehensive validation report"""
        results_path = Path(results_dir)
        
        report = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'results_dir': str(results_path),
            'structure_validation': {},
            'policy_analysis': {},
            'q_table_analysis': {},
            'hyperparameters': {}
        }
        
        # Validate structure
        is_valid, issues = ValidationUtils.validate_results_structure(results_dir)
        report['structure_validation'] = {
            'valid': is_valid,
            'issues': issues
        }
        
        if not is_valid:
            return report
        
        # Load and analyze each fold
        policies = {}
        for fold in ['fold1', 'fold2', 'fold3']:
            fold_dir = results_path / fold
            
            # Load policy
            policy_path = fold_dir / 'policy.json'
            with open(policy_path) as f:
                policy = json.load(f)
            policies[fold] = policy
            
            # Validate policy format
            policy_valid, policy_errors = ValidationUtils.validate_policy_format(policy)
            report['policy_analysis'][fold] = {
                'valid': policy_valid,
                'errors': policy_errors,
                'statistics': PolicyAnalyzer.extract_state_action_statistics(policy)
            }
            
            # Load and analyze Q-table
            q_table_path = fold_dir / 'q_table.npy'
            q_table = PolicyAnalyzer.load_q_table(str(q_table_path))
            report['q_table_analysis'][fold] = {
                'shape': list(q_table.shape),
                'dtype': str(q_table.dtype),
                'mean': float(np.mean(q_table)),
                'std': float(np.std(q_table)),
                'min': float(np.min(q_table)),
                'max': float(np.max(q_table)),
                'sparsity': float(np.sum(q_table == 0) / q_table.size)
            }
            
            # Load hyperparameters
            hyperparams_path = fold_dir / 'hyperparameters.json'
            with open(hyperparams_path) as f:
                hyperparams = json.load(f)
            report['hyperparameters'][fold] = hyperparams
        
        # Analyze policy diversity
        report['policy_diversity'] = PolicyAnalyzer.analyze_policy_diversity(policies)
        
        # Compare Q-tables across folds
        q_tables = {
            fold: PolicyAnalyzer.load_q_table(str(results_path / fold / 'q_table.npy'))
            for fold in ['fold1', 'fold2', 'fold3']
        }
        
        report['q_table_comparisons'] = {
            'fold1_vs_fold2': PolicyAnalyzer.compare_q_tables(q_tables['fold1'], q_tables['fold2']),
            'fold2_vs_fold3': PolicyAnalyzer.compare_q_tables(q_tables['fold2'], q_tables['fold3']),
            'fold1_vs_fold3': PolicyAnalyzer.compare_q_tables(q_tables['fold1'], q_tables['fold3'])
        }
        
        return report


def print_validation_report(report: Dict):
    """Print validation report in human-readable format"""
    print("\n" + "="*70)
    print("Q-LEARNING TRAINING VALIDATION REPORT")
    print("="*70)
    
    print(f"\nTimestamp: {report['timestamp']}")
    print(f"Results Directory: {report['results_dir']}")
    
    # Structure validation
    print("\n" + "-"*70)
    print("STRUCTURE VALIDATION")
    print("-"*70)
    is_valid = report['structure_validation']['valid']
    print(f"Valid: {'✓ YES' if is_valid else '✗ NO'}")
    if report['structure_validation']['issues']:
        print("Issues:")
        for issue, details in report['structure_validation']['issues'].items():
            print(f"  - {issue}: {details}")
    
    if not is_valid:
        print("\nCannot proceed with further analysis due to structure issues.")
        return
    
    # Policy analysis
    print("\n" + "-"*70)
    print("POLICY ANALYSIS")
    print("-"*70)
    for fold, analysis in report['policy_analysis'].items():
        print(f"\n{fold}:")
        print(f"  Valid: {'✓ YES' if analysis['valid'] else '✗ NO'}")
        stats = analysis['statistics']
        print(f"  States: {stats['n_states']}")
        print(f"  Unique Actions: {stats['n_unique_actions']}")
        print(f"  Q-Value Range: [{stats['q_value_stats']['min']:.4f}, {stats['q_value_stats']['max']:.4f}]")
        print(f"  Q-Value Mean: {stats['q_value_stats']['mean']:.4f} (±{stats['q_value_stats']['std']:.4f})")
        print(f"  Top Actions: {dict(list(pd.Series(stats['action_distribution']).nlargest(3).items()))}")
    
    # Q-Table analysis
    print("\n" + "-"*70)
    print("Q-TABLE ANALYSIS")
    print("-"*70)
    for fold, analysis in report['q_table_analysis'].items():
        print(f"\n{fold}:")
        print(f"  Shape: {analysis['shape']}")
        print(f"  Value Range: [{analysis['min']:.4f}, {analysis['max']:.4f}]")
        print(f"  Mean: {analysis['mean']:.4f} (±{analysis['std']:.4f})")
        print(f"  Sparsity: {analysis['sparsity']:.2%}")
    
    # Policy diversity
    print("\n" + "-"*70)
    print("POLICY DIVERSITY ANALYSIS")
    print("-"*70)
    diversity = report['policy_diversity']['summary']
    print(f"Total States: {diversity['total_states']}")
    print(f"Average Agreement Across Folds: {diversity['avg_agreement']:.2%}")
    print(f"Perfect Agreement States: {diversity['perfect_agreement_states']}")
    print(f"Diversity Score: {diversity['diversity_score']:.4f} (0=identical, 1=completely different)")
    
    # Q-Table comparisons
    print("\n" + "-"*70)
    print("Q-TABLE SIMILARITY ACROSS FOLDS")
    print("-"*70)
    for comparison, metrics in report['q_table_comparisons'].items():
        print(f"\n{comparison}:")
        print(f"  Mean Difference: {metrics['mean_diff']:.6f}")
        print(f"  Max Difference: {metrics['max_diff']:.6f}")
        print(f"  Correlation: {metrics['correlation']:.4f}")
    
    # Hyperparameters
    print("\n" + "-"*70)
    print("OPTIMAL HYPERPARAMETERS")
    print("-"*70)
    for fold, hyperparams in report['hyperparameters'].items():
        print(f"\n{fold}:")
        for key, value in hyperparams.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.6f}")
            else:
                print(f"  {key}: {value}")
    
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        results_dir = sys.argv[1]
    else:
        results_dir = Path(__file__).parent / 'results'
    
    print(f"Validating results in: {results_dir}")
    report = ValidationUtils.generate_validation_report(str(results_dir))
    print_validation_report(report)
    
    # Save report
    report_path = Path(results_dir) / 'validation_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to: {report_path}")
