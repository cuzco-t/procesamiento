#!/usr/bin/env python
"""
Quick start script for Q-Learning training
Run this script to execute the entire training pipeline
"""

import sys
import subprocess
from pathlib import Path


def run_command(cmd, description):
    """Run a command and report status"""
    print(f"\n{'='*70}")
    print(f"{description}")
    print(f"{'='*70}")
    print(f"Command: {' '.join(cmd)}")
    print()
    
    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n✓ {description} - SUCCESS")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ {description} - FAILED")
        print(f"Error code: {e.returncode}")
        return False


def main():
    """Main execution"""
    
    project_root = Path(__file__).parent.parent.parent.parent
    training_dir = Path(__file__).parent
    
    print("\n" + "="*70)
    print("Q-LEARNING TRAINING PIPELINE")
    print("="*70)
    print(f"Project Root: {project_root}")
    print(f"Training Directory: {training_dir}")
    
    # Step 1: Install dependencies
    print("\n[STEP 1/4] Checking dependencies...")
    deps_file = project_root / 'requirements_qlearning.txt'
    if deps_file.exists():
        success = run_command(
            [sys.executable, '-m', 'pip', 'install', '-r', str(deps_file)],
            "Installing dependencies"
        )
        if not success:
            print("\nFailed to install dependencies. Please install manually:")
            print(f"  pip install -r {deps_file}")
            return 1
    else:
        print(f"Warning: {deps_file} not found")
    
    # Step 2: Run training
    print("\n[STEP 2/4] Running Q-Learning training...")
    training_script = training_dir / 'q-learing.py'
    success = run_command(
        [sys.executable, str(training_script)],
        "Q-Learning Training"
    )
    
    if not success:
        print("\nTraining failed. Check the error messages above.")
        return 1
    
    # Step 3: Run validation
    print("\n[STEP 3/4] Validating results...")
    results_dir = training_dir / 'results'
    validation_script = training_dir / 'validation.py'
    success = run_command(
        [sys.executable, str(validation_script), str(results_dir)],
        "Validating training results"
    )
    
    if not success:
        print("\nValidation failed. Check the error messages above.")
        return 1
    
    # Step 4: Load and demo models
    print("\n[STEP 4/4] Demonstrating model usage...")
    load_script = training_dir / 'load_model.py'
    success = run_command(
        [sys.executable, str(load_script), str(results_dir)],
        "Loading and demonstrating trained models"
    )
    
    if not success:
        print("\nModel loading failed. Check the error messages above.")
        return 1
    
    # Summary
    print("\n" + "="*70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\nResults saved to: {results_dir}")
    print("\nOutput files:")
    print("  - results/fold1/q_table.npy          (Q-table for fold 1)")
    print("  - results/fold1/policy.json          (Policy for fold 1)")
    print("  - results/fold1/hyperparameters.json (Best hyperparameters for fold 1)")
    print("  - results/fold2/... (same for fold 2)")
    print("  - results/fold3/... (same for fold 3)")
    print("  - results/summary.json               (Overall summary)")
    print("  - results/validation_report.json     (Validation results)")
    
    print("\nNext steps:")
    print("  1. Review the results in the 'results/' directory")
    print("  2. Use load_model.py to make predictions with trained models")
    print("  3. Analyze policies and performance metrics")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
