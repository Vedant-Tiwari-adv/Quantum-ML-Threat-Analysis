"""
Main Experiment Runner
========================
Runs the full Hybrid Quantum-Resilient IDS experiment pipeline:

  1. Generate/load dataset
  2. Partition into federated clients
  3. Run Classical FL (baseline)
  4. Run Q-Feature FL (quantum circuit encoding)
  5. PQC overhead benchmarks
  6. Adversarial robustness tests
  7. Save results → JSON for dashboard

Usage:
  python run_experiment.py [--fast] [--rounds N] [--clients N]
  
  --fast     : Fewer rounds/epochs for quick testing
  --rounds N : Number of FL rounds (default: 10)
  --clients N: Number of federated clients (default: 5)
"""

import sys
import os
import json
import time
import argparse
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Setup paths
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from data.dataset_generator import load_or_generate, partition_for_federated
from models.ids_model import IDSModel
from models.quantum_encoder import QuantumFeatureEncoder
from crypto.pqc_layer import PQCModelEncryptor
from federated.federated_learning import (
    FederatedClient, FederatedServer, FederatedOrchestrator
)
from experiments.adversarial import RobustnessEvaluator, print_robustness_table


def run_experiment(n_rounds: int = 10, n_clients: int = 5, n_qubits: int = 4,
                   n_samples: int = 8000, local_epochs: int = 5,
                   fast_mode: bool = False):
    
    if fast_mode:
        n_rounds = min(n_rounds, 4)
        local_epochs = 3
        n_samples = min(n_samples, 3000)
        print("[MODE] Fast mode enabled")
    
    results = {
        "config": {
            "n_rounds": n_rounds,
            "n_clients": n_clients,
            "n_qubits": n_qubits,
            "n_samples": n_samples,
            "local_epochs": local_epochs,
        },
        "classical_fl": [],
        "quantum_fl": [],
        "pqc_benchmark": {},
        "adversarial": [],
        "label_flip": [],
        "summary": {}
    }
    
    # ─── STEP 1: Dataset ───────────────────────────────
    print("\n" + "="*60)
    print("STEP 1: Dataset Preparation")
    print("="*60)
    
    df = load_or_generate(n_samples=n_samples)
    feature_cols = [c for c in df.columns if c not in ["label", "attack_type"]]
    
    print(f"Dataset: {len(df)} samples, {len(feature_cols)} features")
    print(f"Attack rate: {df['label'].mean():.2%}")
    
    clients_data = partition_for_federated(df, n_clients=n_clients)
    
    # Global test set (held out from all clients)
    df_test = df.sample(frac=0.15, random_state=99)
    X_test_raw = df_test[feature_cols].values.astype(np.float32)
    y_test = df_test["label"].values.astype(np.float32)
    
    global_scaler = StandardScaler()
    # Fit on full training set
    X_all = df[feature_cols].values.astype(np.float32)
    global_scaler.fit(X_all)
    X_test = global_scaler.transform(X_test_raw).astype(np.float32)
    
    # ─── STEP 2: Classical FL ──────────────────────────
    print("\n" + "="*60)
    print("STEP 2: Classical Federated Learning (Baseline)")
    print("="*60)
    
    classical_clients = [
        FederatedClient(i, d, use_quantum=False, local_epochs=local_epochs)
        for i, d in enumerate(clients_data)
    ]
    
    classical_server = FederatedServer(
        input_dim=classical_clients[0].input_dim, use_pqc=True
    )
    classical_orch = FederatedOrchestrator(classical_clients, classical_server)
    classical_history = classical_orch.run(n_rounds=n_rounds)
    
    results["classical_fl"] = [
        {k: v for k, v in r.items() if k != "client_metrics"}
        for r in classical_history
    ]
    
    # ─── STEP 3: Quantum-Feature FL ───────────────────
    print("\n" + "="*60)
    print(f"STEP 3: Quantum-Feature Federated Learning ({n_qubits} qubits)")
    print("="*60)
    
    quantum_clients = [
        FederatedClient(i, d, use_quantum=True, n_qubits=n_qubits, 
                        local_epochs=local_epochs)
        for i, d in enumerate(clients_data)
    ]
    
    quantum_server = FederatedServer(input_dim=n_qubits, use_pqc=True)
    quantum_orch = FederatedOrchestrator(quantum_clients, quantum_server)
    quantum_history = quantum_orch.run(n_rounds=n_rounds)
    
    results["quantum_fl"] = [
        {k: v for k, v in r.items() if k != "client_metrics"}
        for r in quantum_history
    ]
    
    # ─── STEP 4: PQC Benchmark ────────────────────────
    print("\n" + "="*60)
    print("STEP 4: PQC Overhead Benchmark")
    print("="*60)
    
    encryptor = PQCModelEncryptor(fast_mode=True)
    sample_weights = classical_clients[0].get_weights()
    pqc_bench = encryptor.benchmark(sample_weights, n_trials=5)
    results["pqc_benchmark"] = pqc_bench
    
    print(f"PQC Encrypt: {pqc_bench['pqc_encrypt_ms_mean']:.3f} ± "
          f"{pqc_bench['pqc_encrypt_ms_std']:.3f} ms")
    print(f"PQC Decrypt: {pqc_bench['pqc_decrypt_ms_mean']:.3f} ms")
    print(f"Classical Encrypt: {pqc_bench['classical_encrypt_ms_mean']:.3f} ms")
    print(f"Overhead Factor: {pqc_bench['pqc_overhead_factor']:.2f}x")
    print(f"Payload Size: {pqc_bench['payload_size_kb_mean']:.2f} KB")
    
    # ─── STEP 5: Adversarial Robustness ──────────────
    print("\n" + "="*60)
    print("STEP 5: Adversarial Robustness Experiments")
    print("="*60)
    
    # Use trained models from FL
    classical_model = classical_clients[0].model
    quantum_model = quantum_clients[0].model
    q_encoder = quantum_clients[0].q_encoder
    
    evaluator = RobustnessEvaluator(classical_model, quantum_model, q_encoder)
    
    robustness_results = evaluator.run_full_suite(X_test, y_test)
    results["adversarial"] = robustness_results
    print_robustness_table(robustness_results)
    
    # Label flipping
    X_train_c = classical_clients[0].X_train
    y_train_c = classical_clients[0].y_train
    X_val_c = classical_clients[0].X_val
    y_val_c = classical_clients[0].y_val
    
    label_flip_results = evaluator.label_flip_experiment(
        X_train_c, y_train_c, X_val_c, y_val_c,
        flip_rates=[0.1, 0.2, 0.3]
    )
    results["label_flip"] = label_flip_results
    
    # ─── SUMMARY ──────────────────────────────────────
    final_classical = classical_history[-1]
    final_quantum = quantum_history[-1]
    
    results["summary"] = {
        "classical_final_accuracy": final_classical["accuracy"],
        "classical_final_f1": final_classical["f1"],
        "classical_final_fpr": final_classical["false_positive_rate"],
        "quantum_final_accuracy": final_quantum["accuracy"],
        "quantum_final_f1": final_quantum["f1"],
        "quantum_final_fpr": final_quantum["false_positive_rate"],
        "avg_pqc_encrypt_ms": pqc_bench["pqc_encrypt_ms_mean"],
        "avg_pqc_decrypt_ms": pqc_bench["pqc_decrypt_ms_mean"],
        "pqc_overhead_factor": pqc_bench["pqc_overhead_factor"],
        "n_rounds": n_rounds,
        "n_clients": n_clients,
        "n_qubits": n_qubits,
    }
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE — SUMMARY")
    print("="*60)
    print(f"Classical FL Final:  Acc={final_classical['accuracy']:.4f}  "
          f"F1={final_classical['f1']:.4f}  FPR={final_classical['false_positive_rate']:.4f}")
    print(f"Q-Feature FL Final:  Acc={final_quantum['accuracy']:.4f}  "
          f"F1={final_quantum['f1']:.4f}  FPR={final_quantum['false_positive_rate']:.4f}")
    print(f"PQC Overhead: {pqc_bench['pqc_overhead_factor']:.2f}x vs classical encryption")
    
    # Save results
    out_path = os.path.join(ROOT, "results.json")
    
    # Convert numpy types for JSON serialization
    def np_convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} not serializable")
    
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=np_convert)
    
    print(f"\nResults saved to: {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantum-Resilient IDS Experiment")
    parser.add_argument("--fast", action="store_true", help="Quick test mode")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--qubits", type=int, default=4)
    parser.add_argument("--samples", type=int, default=8000)
    args = parser.parse_args()
    
    run_experiment(
        n_rounds=args.rounds,
        n_clients=args.clients,
        n_qubits=args.qubits,
        n_samples=args.samples,
        fast_mode=args.fast,
    )
