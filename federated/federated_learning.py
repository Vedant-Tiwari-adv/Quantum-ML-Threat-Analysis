"""
Federated Learning Orchestrator
=================================
Implements FedAvg (McMahan et al., 2017) for distributed IDS.

Flow per round:
  1. Server broadcasts global model weights to selected clients
  2. Each client trains locally for E epochs
  3. Client encrypts weights with PQC
  4. Server aggregates (weighted average by dataset size)
  5. Server updates global model

Features:
  - Configurable rounds, clients per round, local epochs
  - PQC encryption/decryption at each communication step  
  - Tracks per-round metrics: accuracy, F1, crypto overhead
  - Supports classical FL vs Q-Feature FL comparison
"""

import numpy as np
import sys
import os
import time
from typing import List, Dict, Optional, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.ids_model import IDSModel
from models.quantum_encoder import QuantumFeatureEncoder
from crypto.pqc_layer import PQCModelEncryptor


class FederatedClient:
    """
    Represents one IoT node in the federated network.
    Holds local data, trains local model, handles encryption.
    """
    
    def __init__(self, client_id: int, data_df, use_quantum: bool = False,
                 n_qubits: int = 4, local_epochs: int = 5, lr: float = 0.001):
        self.id = client_id
        self.use_quantum = use_quantum
        self.local_epochs = local_epochs
        self.lr = lr
        
        # Preprocess local data
        feature_cols = [c for c in data_df.columns if c not in ["label", "attack_type"]]
        X = data_df[feature_cols].values.astype(np.float32)
        y = data_df["label"].values.astype(np.float32)
        
        # Train/val split
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Normalize
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train).astype(np.float32)
        self.X_val = self.scaler.transform(self.X_val).astype(np.float32)
        
        # Quantum encoder (fit on local data)
        self.q_encoder = None
        if use_quantum:
            self.q_encoder = QuantumFeatureEncoder(n_qubits=n_qubits, n_layers=2,
                                                    random_state=client_id)
            print(f"  [Client {client_id}] Fitting quantum encoder...")
            self.X_train_q = self.q_encoder.fit_transform(self.X_train)
            self.X_val_q = self.q_encoder.transform(self.X_val)
            self.input_dim = n_qubits
        else:
            self.input_dim = self.X_train.shape[1]
        
        self.model = None
        self.n_train = len(self.X_train)
        print(f"  [Client {client_id}] {self.n_train} train samples | "
              f"{'Q-feature' if use_quantum else 'Classical'} | "
              f"Input dim: {self.input_dim}")
    
    def init_model(self, global_weights: List[Dict] = None):
        """Initialize or reset model with global weights."""
        self.model = IDSModel(
            input_dim=self.input_dim,
            hidden_dims=[64, 32]
        )
        if global_weights is not None:
            self.model.set_all_weights(global_weights)
    
    def local_train(self) -> Dict:
        """Train on local data for E epochs. Returns metrics."""
        X = self.X_train_q if self.use_quantum else self.X_train
        X_v = self.X_val_q if self.use_quantum else self.X_val
        
        t0 = time.perf_counter()
        history = self.model.fit(
            X, self.y_train,
            epochs=self.local_epochs,
            batch_size=min(64, len(X)),
            lr=self.lr,
            verbose=False
        )
        train_time = time.perf_counter() - t0
        
        metrics = self.model.evaluate(X_v, self.y_val)
        metrics["train_time_s"] = train_time
        metrics["client_id"] = self.id
        
        return metrics
    
    def get_weights(self) -> List[Dict]:
        return self.model.get_all_weights()
    
    def set_weights(self, weights: List[Dict]):
        if self.model is None:
            self.init_model(weights)
        else:
            self.model.set_all_weights(weights)
    
    def evaluate(self) -> Dict:
        X = self.X_train_q if self.use_quantum else self.X_train
        X_v = self.X_val_q if self.use_quantum else self.X_val
        return self.model.evaluate(X_v, self.y_val)


class FederatedServer:
    """
    Central aggregation server.
    Handles weight aggregation, global model maintenance, PQC.
    """
    
    def __init__(self, input_dim: int, use_pqc: bool = True):
        self.input_dim = input_dim
        self.use_pqc = use_pqc
        self.global_model = IDSModel(input_dim=input_dim, hidden_dims=[64, 32])
        self.encryptor = PQCModelEncryptor(fast_mode=True) if use_pqc else None
        self.pk = None
        self.sk = None
        
        if use_pqc:
            self.pk, self.sk = self.encryptor.generate_keys()
            print(f"  [Server] PQC keys generated (Kyber-512 simulation)")
    
    def get_global_weights(self) -> List[Dict]:
        return self.global_model.get_all_weights()
    
    def broadcast_to_client(self, client: FederatedClient):
        """Send global weights to client (with optional PQC)."""
        weights = self.get_global_weights()
        client.set_weights(weights)
    
    def receive_from_client(self, client: FederatedClient, 
                            encrypted_payload: Dict = None) -> Tuple[List[Dict], Dict]:
        """Receive and decrypt weights from client."""
        if self.use_pqc and encrypted_payload is not None:
            weights, timing = self.encryptor.decrypt_weights(encrypted_payload, self.sk)
            return weights, timing
        else:
            return client.get_weights(), {"decryption_time_ms": 0}
    
    def fedavg_aggregate(self, client_weights_list: List[List[Dict]], 
                          client_sizes: List[int]) -> List[Dict]:
        """
        FedAvg: weighted average of client model weights.
        Larger clients contribute proportionally more.
        """
        total_samples = sum(client_sizes)
        weights_factors = [n / total_samples for n in client_sizes]
        
        n_layers = len(client_weights_list[0])
        aggregated = []
        
        for layer_idx in range(n_layers):
            agg_W = np.zeros_like(client_weights_list[0][layer_idx]["W"])
            agg_b = np.zeros_like(client_weights_list[0][layer_idx]["b"])
            
            for c_weights, factor in zip(client_weights_list, weights_factors):
                agg_W += factor * c_weights[layer_idx]["W"]
                agg_b += factor * c_weights[layer_idx]["b"]
            
            aggregated.append({"W": agg_W, "b": agg_b})
        
        return aggregated
    
    def update_global_model(self, aggregated_weights: List[Dict]):
        self.global_model.set_all_weights(aggregated_weights)


class FederatedOrchestrator:
    """
    Runs the full federated learning experiment.
    """
    
    def __init__(self, clients: List[FederatedClient], server: FederatedServer,
                 clients_per_round: float = 1.0, use_pqc: bool = True):
        self.clients = clients
        self.server = server
        self.clients_per_round = clients_per_round  # fraction
        self.use_pqc = use_pqc
        
        self.round_history = []
        self.crypto_history = []
    
    def select_clients(self, n_total: int) -> List[int]:
        """Random subset of clients per round."""
        n_select = max(1, int(n_total * self.clients_per_round))
        return np.random.choice(n_total, n_select, replace=False).tolist()
    
    def run_round(self, round_num: int) -> Dict:
        """Execute one federated learning round."""
        selected_ids = self.select_clients(len(self.clients))
        selected_clients = [self.clients[i] for i in selected_ids]
        
        round_crypto = []
        all_weights = []
        all_sizes = []
        all_metrics = []
        
        # 1. Broadcast global model
        for client in selected_clients:
            self.server.broadcast_to_client(client)
        
        # 2. Local training + encrypted upload
        for client in selected_clients:
            # Local training
            metrics = client.local_train()
            all_metrics.append(metrics)
            all_sizes.append(client.n_train)
            
            # Encrypt weights
            if self.use_pqc:
                enc_payload = self.server.encryptor.encrypt_weights(
                    client.get_weights(), self.server.pk
                )
                weights, decrypt_timing = self.server.receive_from_client(
                    client, enc_payload
                )
                round_crypto.append({
                    "encryption_time_ms": enc_payload["encryption_time_ms"],
                    "decryption_time_ms": decrypt_timing["decryption_time_ms"],
                    "payload_kb": enc_payload["encrypted_size"] / 1024,
                })
            else:
                weights = client.get_weights()
                round_crypto.append({
                    "encryption_time_ms": 0, 
                    "decryption_time_ms": 0, 
                    "payload_kb": 0
                })
            
            all_weights.append(weights)
        
        # 3. FedAvg aggregation
        aggregated = self.server.fedavg_aggregate(all_weights, all_sizes)
        self.server.update_global_model(aggregated)
        
        # 4. Compute round-level stats
        avg_accuracy = np.mean([m["accuracy"] for m in all_metrics])
        avg_f1 = np.mean([m["f1"] for m in all_metrics])
        avg_fpr = np.mean([m["false_positive_rate"] for m in all_metrics])
        avg_loss = np.mean([m["loss"] for m in all_metrics])
        
        avg_enc = np.mean([c["encryption_time_ms"] for c in round_crypto])
        avg_dec = np.mean([c["decryption_time_ms"] for c in round_crypto])
        avg_kb = np.mean([c["payload_kb"] for c in round_crypto])
        
        round_result = {
            "round": round_num,
            "n_clients": len(selected_clients),
            "accuracy": avg_accuracy,
            "f1": avg_f1,
            "false_positive_rate": avg_fpr,
            "loss": avg_loss,
            "encryption_ms": avg_enc,
            "decryption_ms": avg_dec,
            "payload_kb": avg_kb,
            "client_metrics": all_metrics,
        }
        
        self.round_history.append(round_result)
        return round_result
    
    def run(self, n_rounds: int = 10, verbose: bool = True) -> List[Dict]:
        """Run full federated training."""
        print(f"\n{'='*60}")
        print(f"Starting Federated Learning: {n_rounds} rounds, "
              f"{len(self.clients)} clients, PQC={'ON' if self.use_pqc else 'OFF'}")
        print(f"{'='*60}")
        
        # Initialize all client models
        initial_weights = self.server.get_global_weights()
        for client in self.clients:
            client.init_model(initial_weights)
        
        for r in range(1, n_rounds + 1):
            result = self.run_round(r)
            if verbose:
                print(f"Round {r:2d}/{n_rounds} | "
                      f"Acc: {result['accuracy']:.4f} | "
                      f"F1: {result['f1']:.4f} | "
                      f"FPR: {result['false_positive_rate']:.4f} | "
                      f"Enc: {result['encryption_ms']:.2f}ms | "
                      f"KB: {result['payload_kb']:.1f}")
        
        return self.round_history


def run_comparison_experiment(clients_data, n_rounds: int = 8, 
                               n_qubits: int = 4) -> Dict:
    """
    Run both Classical FL and Q-Feature FL, compare results.
    Returns dict with both histories.
    """
    print("\n" + "="*60)
    print("EXPERIMENT: Classical FL vs Q-Feature FL")
    print("="*60)
    
    # ── Classical FL ──
    print("\n[1/2] Classical Federated Learning...")
    classical_clients = []
    for i, df in enumerate(clients_data):
        c = FederatedClient(i, df, use_quantum=False, local_epochs=5)
        classical_clients.append(c)
    
    classical_server = FederatedServer(
        input_dim=classical_clients[0].input_dim, use_pqc=True
    )
    classical_orch = FederatedOrchestrator(
        classical_clients, classical_server, use_pqc=True
    )
    classical_history = classical_orch.run(n_rounds=n_rounds)
    
    # ── Q-Feature FL ──
    print(f"\n[2/2] Quantum-Feature Federated Learning ({n_qubits} qubits)...")
    quantum_clients = []
    for i, df in enumerate(clients_data):
        c = FederatedClient(i, df, use_quantum=True, n_qubits=n_qubits, local_epochs=5)
        quantum_clients.append(c)
    
    quantum_server = FederatedServer(
        input_dim=n_qubits, use_pqc=True
    )
    quantum_orch = FederatedOrchestrator(
        quantum_clients, quantum_server, use_pqc=True
    )
    quantum_history = quantum_orch.run(n_rounds=n_rounds)
    
    return {
        "classical": classical_history,
        "quantum": quantum_history,
    }
