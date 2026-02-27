"""
Quantum Feature Encoding Layer (Simulated)
==========================================
Simulates a parameterized quantum circuit for feature transformation.
Uses angle encoding + ZZ-entanglement layer + expectation value extraction.

No real quantum hardware needed — all matrix math via numpy.
Equivalent to what you'd run on Qiskit Aer (statevector simulator).

Why this matters:
- QML hypothesis: quantum circuits can capture feature correlations
  in exponentially large Hilbert space
- We test if this encoding improves IDS robustness vs classical features
"""

import numpy as np
from typing import List, Tuple


# ─────────────────────────────────────────────
# Core Quantum Gates (2x2 matrices)
# ─────────────────────────────────────────────

def Rx(theta: float) -> np.ndarray:
    """Rotation around X-axis."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])

def Ry(theta: float) -> np.ndarray:
    """Rotation around Y-axis."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]])

def Rz(theta: float) -> np.ndarray:
    """Rotation around Z-axis."""
    return np.array([[np.exp(-1j * theta / 2), 0],
                     [0, np.exp(1j * theta / 2)]])

def CNOT() -> np.ndarray:
    """Controlled-NOT gate (4x4)."""
    return np.array([[1, 0, 0, 0],
                     [0, 1, 0, 0],
                     [0, 0, 0, 1],
                     [0, 0, 1, 0]], dtype=complex)

def H_gate() -> np.ndarray:
    """Hadamard gate."""
    return np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)

def kron_n(*gates) -> np.ndarray:
    """Tensor product of multiple gates."""
    result = gates[0]
    for g in gates[1:]:
        result = np.kron(result, g)
    return result

def I() -> np.ndarray:
    return np.eye(2, dtype=complex)

def Z_obs() -> np.ndarray:
    return np.array([[1, 0], [0, -1]], dtype=complex)


# ─────────────────────────────────────────────
# Quantum Circuit Simulator
# ─────────────────────────────────────────────

class QuantumCircuit:
    """
    Minimal statevector quantum circuit simulator.
    Supports angle encoding + parameterized variational layers.
    """
    
    def __init__(self, n_qubits: int):
        self.n_qubits = n_qubits
        self.dim = 2 ** n_qubits
        self.state = self._zero_state()
    
    def _zero_state(self) -> np.ndarray:
        """Initialize |0...0> state."""
        state = np.zeros(self.dim, dtype=complex)
        state[0] = 1.0
        return state
    
    def reset(self):
        self.state = self._zero_state()
    
    def apply_single(self, gate: np.ndarray, qubit: int):
        """Apply single-qubit gate to specified qubit."""
        ops = [I()] * self.n_qubits
        ops[qubit] = gate
        full_gate = ops[0]
        for op in ops[1:]:
            full_gate = np.kron(full_gate, op)
        self.state = full_gate @ self.state
    
    def apply_cnot(self, control: int, target: int):
        """Apply CNOT gate between control and target qubits."""
        dim = self.dim
        new_state = self.state.copy()
        for i in range(dim):
            bits = format(i, f'0{self.n_qubits}b')
            if bits[control] == '1':
                # Flip target bit
                target_flipped = list(bits)
                target_flipped[target] = '1' if bits[target] == '0' else '0'
                j = int(''.join(target_flipped), 2)
                new_state[j] = self.state[i]
                new_state[i] = self.state[j]
        self.state = new_state
    
    def hadamard_layer(self):
        """Apply Hadamard to all qubits."""
        for q in range(self.n_qubits):
            self.apply_single(H_gate(), q)
    
    def angle_encoding(self, features: np.ndarray):
        """
        Encode features as rotation angles (RY encoding).
        Maps feature values to [-π, π] range.
        """
        assert len(features) == self.n_qubits, \
            f"Need exactly {self.n_qubits} features, got {len(features)}"
        
        # Normalize features to [-π, π]
        angles = np.pi * np.tanh(features)  # tanh squashes to (-1,1) then *pi
        
        for q, theta in enumerate(angles):
            self.apply_single(Ry(float(theta)), q)
    
    def variational_layer(self, params: np.ndarray):
        """
        Parameterized rotation layer: Rz(θ) on each qubit.
        params shape: (n_qubits,)
        """
        for q, theta in enumerate(params):
            self.apply_single(Rz(float(theta)), q)
    
    def entanglement_layer(self):
        """ZZ-entanglement: chain of CNOT gates."""
        for q in range(self.n_qubits - 1):
            self.apply_cnot(q, q + 1)
        # Wrap-around for circular entanglement
        if self.n_qubits > 2:
            self.apply_cnot(self.n_qubits - 1, 0)
    
    def measure_z(self, qubit: int) -> float:
        """
        Measure expectation value of Pauli-Z on qubit.
        <ψ|Z_q|ψ> — returns value in [-1, 1]
        """
        # Build Z observable for this qubit
        ops = [I()] * self.n_qubits
        ops[qubit] = Z_obs()
        obs = ops[0]
        for op in ops[1:]:
            obs = np.kron(obs, op)
        
        expectation = np.real(self.state.conj() @ obs @ self.state)
        return float(expectation)
    
    def measure_all_z(self) -> np.ndarray:
        """Return <Z> expectation values for all qubits."""
        return np.array([self.measure_z(q) for q in range(self.n_qubits)])


# ─────────────────────────────────────────────
# QML Feature Encoder
# ─────────────────────────────────────────────

class QuantumFeatureEncoder:
    """
    Parameterized Quantum Circuit (PQC) for feature transformation.
    
    Architecture:
    1. Hadamard layer (superposition)
    2. Angle encoding (embed input features as RY rotations)
    3. Variational layer (trainable Rz rotations)
    4. Entanglement (CNOT chain)
    5. Variational layer (second set of params)
    6. Measurement (expectation values)
    
    Output: n_qubits expectation values → quantum features
    """
    
    def __init__(self, n_qubits: int = 4, n_layers: int = 2, random_state: int = 42):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.circuit = QuantumCircuit(n_qubits)
        
        # Initialize variational parameters
        np.random.seed(random_state)
        self.params = np.random.uniform(
            -np.pi, np.pi, 
            size=(n_layers, n_qubits)
        )
        
        # Feature selection indices (which features to encode)
        # Empirically chosen: high-variance, low-correlation features
        self.feature_indices = None  # Set during fit
    
    def fit(self, X: np.ndarray):
        """Select top features by variance for encoding."""
        variances = np.var(X, axis=0)
        top_idx = np.argsort(variances)[-self.n_qubits:]
        self.feature_indices = top_idx
        print(f"[QEncoder] Selected feature indices: {self.feature_indices}")
        print(f"[QEncoder] Circuit: {self.n_qubits} qubits, {self.n_layers} variational layers")
        print(f"[QEncoder] Hilbert space dim: 2^{self.n_qubits} = {2**self.n_qubits}")
        return self
    
    def _encode_single(self, x: np.ndarray) -> np.ndarray:
        """Encode a single sample through the quantum circuit."""
        features = x[self.feature_indices]
        
        self.circuit.reset()
        
        for layer in range(self.n_layers):
            self.circuit.hadamard_layer()
            self.circuit.angle_encoding(features)
            self.circuit.variational_layer(self.params[layer])
            self.circuit.entanglement_layer()
        
        return self.circuit.measure_all_z()
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform all samples through quantum circuit."""
        assert self.feature_indices is not None, "Call fit() first"
        return np.array([self._encode_single(x) for x in X])
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
    
    def update_params(self, grad: np.ndarray, lr: float = 0.01):
        """Parameter shift rule — gradient update for variational params."""
        self.params -= lr * grad.reshape(self.params.shape)


# ─────────────────────────────────────────────
# Benchmark: Classical vs Quantum features
# ─────────────────────────────────────────────

def compare_feature_spaces(X_classical: np.ndarray, 
                            X_quantum: np.ndarray,
                            y: np.ndarray) -> dict:
    """Compare classical vs quantum feature spaces."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    
    # Classical (top-4 features by variance)
    variances = np.var(X_classical, axis=0)
    top4_idx = np.argsort(variances)[-4:]
    X_top4 = X_classical[:, top4_idx]
    
    scaler = StandardScaler()
    
    X_classical_scaled = scaler.fit_transform(X_top4)
    X_quantum_scaled = scaler.fit_transform(X_quantum)
    
    model_c = LogisticRegression(max_iter=200, random_state=42)
    model_q = LogisticRegression(max_iter=200, random_state=42)
    
    scores_c = cross_val_score(model_c, X_classical_scaled, y, cv=5, scoring='f1')
    scores_q = cross_val_score(model_q, X_quantum_scaled, y, cv=5, scoring='f1')
    
    return {
        "classical_f1_mean": scores_c.mean(),
        "classical_f1_std": scores_c.std(),
        "quantum_f1_mean": scores_q.mean(),
        "quantum_f1_std": scores_q.std(),
    }


if __name__ == "__main__":
    print("=== Quantum Feature Encoder Test ===\n")
    
    # Synthetic test
    np.random.seed(0)
    X_test = np.random.randn(20, 42)
    
    encoder = QuantumFeatureEncoder(n_qubits=4, n_layers=2)
    encoder.fit(X_test)
    
    print("\nEncoding single sample...")
    x_single = X_test[0]
    q_features = encoder._encode_single(x_single)
    print(f"Input (4 features): {x_single[encoder.feature_indices].round(3)}")
    print(f"Quantum output (expectation values): {q_features.round(4)}")
    print(f"All values in [-1, 1]: {np.all(np.abs(q_features) <= 1.0)}")
    
    print("\nTransforming 20 samples...")
    X_q = encoder.transform(X_test)
    print(f"Output shape: {X_q.shape}")
    print(f"Feature range: [{X_q.min():.3f}, {X_q.max():.3f}]")
    print(f"Mean per qubit: {X_q.mean(axis=0).round(3)}")
