"""
Adversarial Robustness Experiments
=====================================
Tests IDS model resilience under various attack scenarios:

1. Gaussian Noise Attack — add noise to input features
2. Feature Perturbation Attack — systematically shift key features
3. Label Flipping Attack — Byzantine client sends corrupted labels

Produces comparison table: Classical FL vs Q-Feature FL under attack.
"""

import numpy as np
import sys
import os
from typing import Dict, List, Tuple
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.ids_model import IDSModel
from models.quantum_encoder import QuantumFeatureEncoder


# ─────────────────────────────────────────────
# Attack Implementations
# ─────────────────────────────────────────────

def gaussian_noise_attack(X: np.ndarray, noise_std: float = 0.5) -> np.ndarray:
    """
    Add Gaussian noise to feature vectors.
    Simulates sensor noise or evasion by perturbing traffic statistics.
    """
    noise = np.random.randn(*X.shape) * noise_std
    return X + noise

def feature_perturbation_attack(X: np.ndarray, 
                                  perturb_fraction: float = 0.3,
                                  perturb_magnitude: float = 2.0) -> np.ndarray:
    """
    Systematically perturb a fraction of features.
    Simulates adversary who knows feature space and targets key features.
    """
    X_adv = X.copy()
    n_features = X.shape[1]
    n_perturb = int(n_features * perturb_fraction)
    
    # Target highest-variance features (adversary with knowledge)
    variances = np.var(X, axis=0)
    target_features = np.argsort(variances)[-n_perturb:]
    
    X_adv[:, target_features] += perturb_magnitude * np.sign(X_adv[:, target_features])
    return X_adv

def label_flipping_attack(X: np.ndarray, y: np.ndarray, 
                           flip_rate: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Byzantine label flipping: flip fraction of attack→normal labels.
    Simulates compromised client trying to degrade detection rate.
    """
    y_adv = y.copy()
    attack_indices = np.where(y == 1)[0]
    n_flip = int(len(attack_indices) * flip_rate)
    
    if n_flip > 0:
        flip_idx = np.random.choice(attack_indices, n_flip, replace=False)
        y_adv[flip_idx] = 0  # Flip attack → normal
    
    return X, y_adv

def pgd_attack(model: IDSModel, X: np.ndarray, y: np.ndarray,
               epsilon: float = 0.1, n_steps: int = 10, 
               step_size: float = 0.01) -> np.ndarray:
    """
    Projected Gradient Descent (PGD) adversarial attack.
    Simulates strongest first-order adversary.
    """
    X_adv = X.copy()
    
    for step in range(n_steps):
        # Compute gradient via finite differences (model is not differentiable analytically)
        grad = np.zeros_like(X_adv)
        delta = 1e-4
        
        for j in range(X_adv.shape[1]):
            X_plus = X_adv.copy()
            X_plus[:, j] += delta
            X_minus = X_adv.copy()
            X_minus[:, j] -= delta
            
            loss_plus = model.compute_loss(X_plus, y)
            loss_minus = model.compute_loss(X_minus, y)
            grad[:, j] = (loss_plus - loss_minus) / (2 * delta)
        
        # Gradient step
        X_adv = X_adv + step_size * np.sign(grad)
        
        # Project back to epsilon-ball
        X_adv = np.clip(X_adv, X - epsilon, X + epsilon)
    
    return X_adv


# ─────────────────────────────────────────────
# Robustness Evaluator
# ─────────────────────────────────────────────

class RobustnessEvaluator:
    """
    Evaluates model robustness against multiple attack types.
    Compares classical vs quantum-feature models.
    """
    
    def __init__(self, classical_model: IDSModel, quantum_model: IDSModel,
                 q_encoder: QuantumFeatureEncoder = None):
        self.classical_model = classical_model
        self.quantum_model = quantum_model
        self.q_encoder = q_encoder
    
    def evaluate_under_attack(self, X: np.ndarray, y: np.ndarray,
                               attack_fn, attack_name: str, 
                               **attack_kwargs) -> Dict:
        """Run both models under a given attack, return metrics."""
        
        # Clean performance (baseline)
        clean_c = self.classical_model.evaluate(X, y)
        
        # Apply attack
        X_adv = attack_fn(X, **attack_kwargs)
        
        # Classical model on adversarial inputs
        adv_c = self.classical_model.evaluate(X_adv, y)
        
        # Quantum model — encode then evaluate
        if self.q_encoder is not None:
            X_q_clean = self.q_encoder.transform(X)
            X_q_adv = self.q_encoder.transform(X_adv)  # Quantum encoding acts as filter
            clean_q = self.quantum_model.evaluate(X_q_clean, y)
            adv_q = self.quantum_model.evaluate(X_q_adv, y)
        else:
            clean_q = clean_c
            adv_q = adv_c
        
        classical_drop = clean_c["accuracy"] - adv_c["accuracy"]
        quantum_drop = clean_q["accuracy"] - adv_q["accuracy"]
        
        return {
            "attack": attack_name,
            "classical_clean_acc": clean_c["accuracy"],
            "classical_adv_acc": adv_c["accuracy"],
            "classical_acc_drop": classical_drop,
            "classical_clean_f1": clean_c["f1"],
            "classical_adv_f1": adv_c["f1"],
            "quantum_clean_acc": clean_q["accuracy"],
            "quantum_adv_acc": adv_q["accuracy"],
            "quantum_acc_drop": quantum_drop,
            "quantum_clean_f1": clean_q["f1"],
            "quantum_adv_f1": adv_q["f1"],
            "quantum_advantage_acc": classical_drop - quantum_drop,  # positive = Q is better
        }
    
    def run_full_suite(self, X: np.ndarray, y: np.ndarray) -> List[Dict]:
        """Run all attack experiments."""
        results = []
        
        print("\n[Adversarial] Running robustness experiments...")
        
        # Attack 1: Gaussian Noise (mild)
        print("  [1/4] Gaussian noise (σ=0.3)...")
        r = self.evaluate_under_attack(X, y, gaussian_noise_attack, 
                                        "Gaussian Noise (σ=0.3)", noise_std=0.3)
        results.append(r)
        
        # Attack 2: Gaussian Noise (strong)
        print("  [2/4] Gaussian noise (σ=1.0)...")
        r = self.evaluate_under_attack(X, y, gaussian_noise_attack,
                                        "Gaussian Noise (σ=1.0)", noise_std=1.0)
        results.append(r)
        
        # Attack 3: Feature Perturbation
        print("  [3/4] Feature perturbation (30% features)...")
        r = self.evaluate_under_attack(X, y, feature_perturbation_attack,
                                        "Feature Perturbation (30%)",
                                        perturb_fraction=0.3, perturb_magnitude=2.0)
        results.append(r)
        
        # Attack 4: Feature Perturbation (strong)
        print("  [4/4] Feature perturbation (60% features)...")
        r = self.evaluate_under_attack(X, y, feature_perturbation_attack,
                                        "Feature Perturbation (60%)",
                                        perturb_fraction=0.6, perturb_magnitude=3.0)
        results.append(r)
        
        return results
    
    def label_flip_experiment(self, X_train: np.ndarray, y_train: np.ndarray,
                               X_test: np.ndarray, y_test: np.ndarray,
                               flip_rates: List[float] = [0.1, 0.2, 0.3]) -> List[Dict]:
        """
        Train under label flipping at various rates.
        Simulates Byzantine client.
        """
        results = []
        print("\n[Adversarial] Label flipping experiment...")
        
        for rate in flip_rates:
            _, y_train_flipped = label_flipping_attack(X_train, y_train, flip_rate=rate)
            
            # Retrain classical model
            c_model = IDSModel(input_dim=X_train.shape[1], hidden_dims=[64, 32])
            c_model.fit(X_train, y_train_flipped, epochs=8, verbose=False)
            c_metrics = c_model.evaluate(X_test, y_test)
            
            # Retrain quantum model
            if self.q_encoder is not None:
                X_train_q = self.q_encoder.transform(X_train)
                X_test_q = self.q_encoder.transform(X_test)
                q_model = IDSModel(input_dim=X_train_q.shape[1], hidden_dims=[64, 32])
                q_model.fit(X_train_q, y_train_flipped, epochs=8, verbose=False)
                q_metrics = q_model.evaluate(X_test_q, y_test)
            else:
                q_metrics = c_metrics
            
            results.append({
                "flip_rate": rate,
                "classical_accuracy": c_metrics["accuracy"],
                "classical_f1": c_metrics["f1"],
                "quantum_accuracy": q_metrics["accuracy"],
                "quantum_f1": q_metrics["f1"],
            })
            print(f"  Flip rate {rate:.0%}: Classical acc={c_metrics['accuracy']:.4f} | "
                  f"Quantum acc={q_metrics['accuracy']:.4f}")
        
        return results


def print_robustness_table(results: List[Dict]):
    """Print nicely formatted comparison table."""
    print("\n" + "="*80)
    print("ADVERSARIAL ROBUSTNESS COMPARISON: Classical FL vs Q-Feature FL")
    print("="*80)
    print(f"{'Attack':<30} {'C-Clean':>8} {'C-Adv':>7} {'C-Drop':>7} | "
          f"{'Q-Clean':>8} {'Q-Adv':>7} {'Q-Drop':>7} | {'Q-Adv':>8}")
    print("-"*80)
    
    for r in results:
        print(f"{r['attack']:<30} "
              f"{r['classical_clean_acc']:>8.4f} "
              f"{r['classical_adv_acc']:>7.4f} "
              f"{r['classical_acc_drop']:>7.4f} | "
              f"{r['quantum_clean_acc']:>8.4f} "
              f"{r['quantum_adv_acc']:>7.4f} "
              f"{r['quantum_acc_drop']:>7.4f} | "
              f"{r['quantum_advantage_acc']:>+8.4f}")
    
    print("="*80)
    print("Q-Adv > 0 means quantum model is MORE robust (smaller accuracy drop)")
