"""
IDS Neural Network (Pure NumPy DNN)
====================================
Feed-forward network for binary intrusion detection.
No PyTorch/TF dependency — runs anywhere with numpy.

Architecture: Input → Dense(64) → ReLU → Dropout → Dense(32) → ReLU → Dense(1) → Sigmoid

Supports:
- Forward pass
- Backpropagation
- Weight serialization (for federated aggregation)
- Adversarial testing hooks
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


# ─────────────────────────────────────────────
# Activations
# ─────────────────────────────────────────────

def relu(x):
    return np.maximum(0, x)

def relu_grad(x):
    return (x > 0).astype(float)

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_grad(x):
    s = sigmoid(x)
    return s * (1 - s)

def binary_cross_entropy(y_true, y_pred, eps=1e-8):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


# ─────────────────────────────────────────────
# Dense Layer
# ─────────────────────────────────────────────

class DenseLayer:
    def __init__(self, in_dim: int, out_dim: int, activation: str = "relu"):
        # He initialization
        scale = np.sqrt(2.0 / in_dim)
        self.W = np.random.randn(in_dim, out_dim) * scale
        self.b = np.zeros(out_dim)
        self.activation = activation
        
        # Cache for backprop
        self.x_cache = None
        self.z_cache = None
        
        # Gradients
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        
        # Adam optimizer state
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)
        self.t = 0
    
    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        self.x_cache = x.copy()
        z = x @ self.W + self.b
        self.z_cache = z.copy()
        
        if self.activation == "relu":
            return relu(z)
        elif self.activation == "sigmoid":
            return sigmoid(z)
        else:
            return z  # linear
    
    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            dz = grad_out * relu_grad(self.z_cache)
        elif self.activation == "sigmoid":
            dz = grad_out * sigmoid_grad(self.z_cache)
        else:
            dz = grad_out
        
        self.dW = self.x_cache.T @ dz / len(self.x_cache)
        self.db = dz.mean(axis=0)
        
        return dz @ self.W.T
    
    def adam_update(self, lr: float = 0.001, beta1: float = 0.9, 
                    beta2: float = 0.999, eps: float = 1e-8):
        self.t += 1
        
        self.mW = beta1 * self.mW + (1 - beta1) * self.dW
        self.vW = beta2 * self.vW + (1 - beta2) * self.dW**2
        mW_hat = self.mW / (1 - beta1**self.t)
        vW_hat = self.vW / (1 - beta2**self.t)
        self.W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
        
        self.mb = beta1 * self.mb + (1 - beta1) * self.db
        self.vb = beta2 * self.vb + (1 - beta2) * self.db**2
        mb_hat = self.mb / (1 - beta1**self.t)
        vb_hat = self.vb / (1 - beta2**self.t)
        self.b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
    
    def get_weights(self) -> Dict:
        return {"W": self.W.copy(), "b": self.b.copy()}
    
    def set_weights(self, weights: Dict):
        self.W = weights["W"].copy()
        self.b = weights["b"].copy()


# ─────────────────────────────────────────────
# Full IDS Model
# ─────────────────────────────────────────────

class IDSModel:
    """
    Intrusion Detection System neural network.
    Binary classifier: Normal (0) vs Attack (1)
    """
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = [64, 32], 
                 dropout_rate: float = 0.3):
        self.input_dim = input_dim
        self.dropout_rate = dropout_rate
        
        # Build layers
        dims = [input_dim] + hidden_dims + [1]
        self.layers = []
        
        for i in range(len(dims) - 1):
            act = "sigmoid" if i == len(dims) - 2 else "relu"
            self.layers.append(DenseLayer(dims[i], dims[i+1], activation=act))
        
        self.training_history = {"loss": [], "accuracy": [], "f1": []}
    
    def forward(self, X: np.ndarray, training: bool = False) -> np.ndarray:
        h = X
        for i, layer in enumerate(self.layers):
            h = layer.forward(h, training)
            # Dropout on hidden layers only
            if training and i < len(self.layers) - 1:
                mask = np.random.rand(*h.shape) > self.dropout_rate
                h = h * mask / (1 - self.dropout_rate)
        return h.squeeze()
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probs = self.forward(X, training=False)
        return (probs >= threshold).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X, training=False)
    
    def compute_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        probs = self.forward(X, training=False)
        return binary_cross_entropy(y, probs)
    
    def backward(self, X: np.ndarray, y: np.ndarray) -> float:
        probs = self.forward(X, training=True)
        loss = binary_cross_entropy(y, probs)
        
        # Gradient of BCE + sigmoid output
        grad = (probs - y) / len(y)
        grad = grad.reshape(-1, 1)
        
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        
        return loss
    
    def update_weights(self, lr: float = 0.001):
        for layer in self.layers:
            layer.adam_update(lr=lr)
    
    def train_batch(self, X: np.ndarray, y: np.ndarray, lr: float = 0.001) -> float:
        loss = self.backward(X, y)
        self.update_weights(lr)
        return loss
    
    def fit(self, X: np.ndarray, y: np.ndarray, 
            epochs: int = 10, batch_size: int = 64, lr: float = 0.001,
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
            verbose: bool = True) -> Dict:
        
        n = len(X)
        history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
        
        for epoch in range(epochs):
            # Shuffle
            idx = np.random.permutation(n)
            X_shuf, y_shuf = X[idx], y[idx]
            
            epoch_losses = []
            for start in range(0, n, batch_size):
                Xb = X_shuf[start:start+batch_size]
                yb = y_shuf[start:start+batch_size]
                loss = self.train_batch(Xb, yb, lr)
                epoch_losses.append(loss)
            
            avg_loss = np.mean(epoch_losses)
            preds = self.predict(X)
            acc = (preds == y).mean()
            
            history["loss"].append(avg_loss)
            history["accuracy"].append(acc)
            
            if X_val is not None:
                val_loss = self.compute_loss(X_val, y_val)
                val_preds = self.predict(X_val)
                val_acc = (val_preds == y_val).mean()
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(val_acc)
                
                if verbose and (epoch + 1) % 2 == 0:
                    print(f"  Epoch {epoch+1}/{epochs} | "
                          f"loss: {avg_loss:.4f} | acc: {acc:.4f} | "
                          f"val_loss: {val_loss:.4f} | val_acc: {val_acc:.4f}")
            else:
                if verbose and (epoch + 1) % 2 == 0:
                    print(f"  Epoch {epoch+1}/{epochs} | loss: {avg_loss:.4f} | acc: {acc:.4f}")
        
        return history
    
    def get_all_weights(self) -> List[Dict]:
        """Serialize weights for federated transmission."""
        return [layer.get_weights() for layer in self.layers]
    
    def set_all_weights(self, weights_list: List[Dict]):
        """Deserialize weights received from aggregator."""
        for layer, weights in zip(self.layers, weights_list):
            layer.set_weights(weights)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Full evaluation metrics."""
        probs = self.predict_proba(X)
        preds = (probs >= 0.5).astype(int)
        
        tp = ((preds == 1) & (y == 1)).sum()
        tn = ((preds == 0) & (y == 0)).sum()
        fp = ((preds == 1) & (y == 0)).sum()
        fn = ((preds == 0) & (y == 1)).sum()
        
        accuracy = (tp + tn) / len(y)
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        fpr = fp / (fp + tn + 1e-8)  # False positive rate
        
        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "false_positive_rate": float(fpr),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            "loss": float(self.compute_loss(X, y))
        }


if __name__ == "__main__":
    print("=== IDS Model Test ===\n")
    np.random.seed(42)
    
    # Synthetic test data
    X = np.random.randn(500, 42).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(float)
    
    model = IDSModel(input_dim=42, hidden_dims=[64, 32])
    
    split = 400
    history = model.fit(X[:split], y[:split], epochs=10, lr=0.01,
                        X_val=X[split:], y_val=y[split:], verbose=True)
    
    metrics = model.evaluate(X[split:], y[split:])
    print(f"\nTest Metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
    
    # Weight serialization test
    weights = model.get_all_weights()
    print(f"\nWeight shapes: {[list(w['W'].shape) for w in weights]}")
