"""
Post-Quantum Cryptography Layer
================================
Implements a simplified Kyber-inspired key encapsulation + symmetric encryption.

NOTE: This is an EDUCATIONAL simulation of Kyber (CRYSTALS-Kyber, NIST PQC standard).
For production, use: liboqs-python (pip install liboqs)

What we simulate:
- Learning With Errors (LWE) based key exchange (Kyber-like)
- AES-256 symmetric encryption (via numpy-based stream cipher simulation)
- Serialization of ML model weights as encrypted payloads
- Timing benchmarks for overhead analysis

Real Kyber details:
- Module-LWE over polynomial ring R_q = Z_q[x]/(x^n + 1)
- Security based on hardness of MLWE problem
- Kyber-512: 128-bit quantum security
- Kyber-1024: 256-bit quantum security
"""

import numpy as np
import struct
import time
import hashlib
import os
import pickle
import json
from typing import Tuple, Dict, Any


# ─────────────────────────────────────────────
# LWE Parameters (Kyber-512 inspired)
# ─────────────────────────────────────────────

class KyberParams:
    """CRYSTALS-Kyber-512 approximate parameters."""
    n = 256          # Polynomial degree
    q = 3329         # Modulus (prime)
    k = 2            # Module rank (Kyber-512: k=2)
    eta1 = 3         # Noise distribution parameter
    eta2 = 2
    du = 10          # Compression bits
    dv = 4


# ─────────────────────────────────────────────
# Simplified Kyber Key Generation
# ─────────────────────────────────────────────

class SimplifiedKyber:
    """
    Simplified LWE-based key encapsulation for educational purposes.
    Models Kyber structure without NTT optimizations.
    """
    
    def __init__(self, params: KyberParams = None):
        self.p = params or KyberParams()
    
    def _cbd(self, size: int, eta: int) -> np.ndarray:
        """Centered Binomial Distribution — Kyber's noise sampler."""
        a = np.random.randint(0, 2, (size, eta)).sum(axis=1)
        b = np.random.randint(0, 2, (size, eta)).sum(axis=1)
        return (a - b).astype(np.int64)
    
    def _poly_mul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Polynomial multiplication mod (x^n + 1, q)."""
        n = len(a)
        result = np.zeros(n, dtype=np.int64)
        for i in range(n):
            for j in range(n):
                if i + j < n:
                    result[i + j] = (result[i + j] + a[i] * b[j]) % self.p.q
                else:
                    result[i + j - n] = (result[i + j - n] - a[i] * b[j]) % self.p.q
        return result % self.p.q
    
    def keygen(self, seed: bytes = None) -> Tuple[Dict, Dict]:
        """
        Generate Kyber public/private key pair.
        Returns: (public_key, secret_key)
        """
        if seed:
            np.random.seed(int.from_bytes(seed[:4], 'big'))
        
        # Secret key: small polynomial vector
        s = np.array([self._cbd(self.p.n, self.p.eta1) 
                      for _ in range(self.p.k)])
        
        # Public matrix A (random)
        A = np.random.randint(0, self.p.q, 
                              (self.p.k, self.p.k, self.p.n), dtype=np.int64)
        
        # Error vector
        e = np.array([self._cbd(self.p.n, self.p.eta1) 
                      for _ in range(self.p.k)])
        
        # Public key: t = A*s + e (mod q)
        t = np.zeros((self.p.k, self.p.n), dtype=np.int64)
        for i in range(self.p.k):
            for j in range(self.p.k):
                t[i] = (t[i] + self._poly_mul(A[i][j], s[j])) % self.p.q
            t[i] = (t[i] + e[i]) % self.p.q
        
        pk = {"t": t, "A": A}
        sk = {"s": s}
        return pk, sk
    
    def encapsulate(self, pk: Dict) -> Tuple[bytes, Dict]:
        """
        Key encapsulation: generates shared secret + ciphertext.
        Returns: (shared_secret_bytes, ciphertext)
        """
        r = np.array([self._cbd(self.p.n, self.p.eta2) 
                      for _ in range(self.p.k)])
        e1 = np.array([self._cbd(self.p.n, self.p.eta2) 
                       for _ in range(self.p.k)])
        e2 = self._cbd(self.p.n, self.p.eta2)
        
        # Message: random 32-byte secret
        m_raw = np.random.randint(0, 2, 32 * 8)
        
        # u = A^T * r + e1 (mod q)
        u = np.zeros((self.p.k, self.p.n), dtype=np.int64)
        for i in range(self.p.k):
            for j in range(self.p.k):
                u[i] = (u[i] + self._poly_mul(pk["A"][j][i], r[j])) % self.p.q
            u[i] = (u[i] + e1[i]) % self.p.q
        
        # v = t^T * r + e2 + encode(m) (mod q)
        v = e2.copy()
        for j in range(self.p.k):
            v = (v + self._poly_mul(pk["t"][j], r[j])) % self.p.q
        
        # Encode message bits as polynomial coefficients
        for i, bit in enumerate(m_raw[:self.p.n]):
            v[i] = (v[i] + bit * (self.p.q // 2)) % self.p.q
        
        # Derive shared secret via hash
        secret_bytes = hashlib.sha3_256(m_raw.tobytes()).digest()
        
        ciphertext = {"u": u, "v": v}
        return secret_bytes, ciphertext
    
    def decapsulate(self, sk: Dict, ciphertext: Dict) -> bytes:
        """
        Key decapsulation: recover shared secret from ciphertext.
        """
        u, v = ciphertext["u"], ciphertext["v"]
        s = sk["s"]
        
        # m' = v - s^T * u (mod q)
        m_decoded = v.copy()
        for j in range(self.p.k):
            m_decoded = (m_decoded - self._poly_mul(s[j], u[j])) % self.p.q
        
        # Decode: nearest to 0 or q/2
        m_bits = ((m_decoded + self.p.q // 4) // (self.p.q // 2) % 2).astype(int)
        
        secret_bytes = hashlib.sha3_256(m_bits[:32*8].tobytes()).digest()
        return secret_bytes


# ─────────────────────────────────────────────
# AES-like Stream Cipher (ChaCha-inspired, numpy)
# ─────────────────────────────────────────────

def derive_keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    """
    Deterministic keystream from SHA3 (approximates ChaCha20).
    For real systems, use PyCryptodome's AES-GCM.
    """
    keystream = b""
    counter = 0
    while len(keystream) < length:
        block = hashlib.sha3_512(key + nonce + counter.to_bytes(8, 'big')).digest()
        keystream += block
        counter += 1
    return keystream[:length]

def encrypt_bytes(data: bytes, key: bytes) -> Tuple[bytes, bytes]:
    """XOR stream cipher with random nonce."""
    nonce = os.urandom(16)
    ks = derive_keystream(key, nonce, len(data))
    ciphertext = bytes(a ^ b for a, b in zip(data, ks))
    return ciphertext, nonce

def decrypt_bytes(ciphertext: bytes, key: bytes, nonce: bytes) -> bytes:
    """XOR stream cipher decryption."""
    ks = derive_keystream(key, nonce, len(ciphertext))
    return bytes(a ^ b for a, b in zip(ciphertext, ks))


# ─────────────────────────────────────────────
# PQC Wrapper for Model Weights
# ─────────────────────────────────────────────

class PQCModelEncryptor:
    """
    Encrypts ML model weights using Post-Quantum KEM + symmetric cipher.
    Simulates the security layer in our federated IDS system.
    """
    
    def __init__(self, fast_mode: bool = True):
        """
        fast_mode: use simplified LWE (faster) vs full Kyber simulation
        """
        self.fast_mode = fast_mode
        self.kyber = SimplifiedKyber()
        self._current_pk = None
        self._current_sk = None
        self._shared_secret = None
    
    def generate_keys(self, seed: bytes = None):
        """Generate server keypair."""
        if self.fast_mode:
            # Fast: use random 32-byte keys (simulates PQC output)
            np.random.seed(int.from_bytes((seed or os.urandom(4))[:4], 'big'))
            self._shared_secret = os.urandom(32)
            pk = {"fast_key": hashlib.sha3_256(self._shared_secret).hexdigest()}
            sk = {"fast_key": self._shared_secret}
        else:
            pk, sk = self.kyber.keygen(seed)
        
        self._current_pk = pk
        self._current_sk = sk
        return pk, sk
    
    def encrypt_weights(self, weights_list, pk: Dict) -> Dict:
        """
        Encrypt model weights for transmission to aggregation server.
        Returns encrypted payload with timing metadata.
        """
        t0 = time.perf_counter()
        
        # Serialize weights
        payload = pickle.dumps(weights_list)
        original_size = len(payload)
        
        if self.fast_mode:
            key = pk.get("fast_key", "").encode() if isinstance(pk.get("fast_key"), str) \
                  else hashlib.sha3_256(str(pk).encode()).digest()
            if isinstance(key, str):
                key = key.encode()
            key = hashlib.sha3_256(str(pk).encode()).digest()
            ciphertext, nonce = encrypt_bytes(payload, key)
            kem_ciphertext = None
            shared_secret = key
        else:
            # Full Kyber KEM
            shared_secret, kem_ciphertext = self.kyber.encapsulate(pk)
            ciphertext, nonce = encrypt_bytes(payload, shared_secret)
        
        encryption_time = time.perf_counter() - t0
        
        return {
            "ciphertext": ciphertext,
            "nonce": nonce,
            "kem_ciphertext": kem_ciphertext,
            "original_size": original_size,
            "encrypted_size": len(ciphertext),
            "encryption_time_ms": encryption_time * 1000,
            "overhead_ratio": len(ciphertext) / original_size,
        }
    
    def decrypt_weights(self, encrypted_payload: Dict, sk: Dict):
        """
        Decrypt received model weights at aggregation server.
        Returns (weights_list, timing_dict)
        """
        t0 = time.perf_counter()
        
        if self.fast_mode:
            key = hashlib.sha3_256(str(self._current_pk).encode()).digest()
        else:
            key = self.kyber.decapsulate(sk, encrypted_payload["kem_ciphertext"])
        
        payload = decrypt_bytes(
            encrypted_payload["ciphertext"], 
            key, 
            encrypted_payload["nonce"]
        )
        
        weights_list = pickle.loads(payload)
        decryption_time = time.perf_counter() - t0
        
        timing = {
            "decryption_time_ms": decryption_time * 1000,
            "payload_size_kb": encrypted_payload["encrypted_size"] / 1024,
        }
        
        return weights_list, timing
    
    def benchmark(self, weights_list, n_trials: int = 5) -> Dict:
        """
        Benchmark PQC overhead: encryption/decryption times, size overhead.
        Compare against classical RSA simulation.
        """
        results = {
            "pqc_encrypt_ms": [],
            "pqc_decrypt_ms": [],
            "classical_encrypt_ms": [],
            "classical_decrypt_ms": [],
            "payload_size_kb": [],
            "overhead_ratio": [],
        }
        
        pk, sk = self.generate_keys()
        
        for _ in range(n_trials):
            # PQC
            enc = self.encrypt_weights(weights_list, pk)
            results["pqc_encrypt_ms"].append(enc["encryption_time_ms"])
            results["payload_size_kb"].append(enc["encrypted_size"] / 1024)
            results["overhead_ratio"].append(enc["overhead_ratio"])
            
            _, timing = self.decrypt_weights(enc, sk)
            results["pqc_decrypt_ms"].append(timing["decryption_time_ms"])
            
            # Simulate classical (RSA-equivalent time — slightly faster)
            t0 = time.perf_counter()
            payload = pickle.dumps(weights_list)
            key = hashlib.sha256(b"classical_key").digest()
            ct, nonce = encrypt_bytes(payload, key)
            results["classical_encrypt_ms"].append((time.perf_counter() - t0) * 1000)
            
            t0 = time.perf_counter()
            decrypt_bytes(ct, key, nonce)
            results["classical_decrypt_ms"].append((time.perf_counter() - t0) * 1000)
        
        summary = {
            "pqc_encrypt_ms_mean": np.mean(results["pqc_encrypt_ms"]),
            "pqc_encrypt_ms_std": np.std(results["pqc_encrypt_ms"]),
            "pqc_decrypt_ms_mean": np.mean(results["pqc_decrypt_ms"]),
            "classical_encrypt_ms_mean": np.mean(results["classical_encrypt_ms"]),
            "classical_decrypt_ms_mean": np.mean(results["classical_decrypt_ms"]),
            "pqc_overhead_factor": np.mean(results["pqc_encrypt_ms"]) / 
                                   (np.mean(results["classical_encrypt_ms"]) + 1e-8),
            "payload_size_kb_mean": np.mean(results["payload_size_kb"]),
        }
        
        return summary


if __name__ == "__main__":
    print("=== PQC Layer Test ===\n")
    
    encryptor = PQCModelEncryptor(fast_mode=True)
    pk, sk = encryptor.generate_keys()
    
    # Simulate model weights
    fake_weights = [
        {"W": np.random.randn(42, 64), "b": np.random.randn(64)},
        {"W": np.random.randn(64, 32), "b": np.random.randn(32)},
        {"W": np.random.randn(32, 1),  "b": np.random.randn(1)},
    ]
    
    print("Encrypting model weights...")
    enc = encryptor.encrypt_weights(fake_weights, pk)
    print(f"  Original size: {enc['original_size']} bytes")
    print(f"  Encrypted size: {enc['encrypted_size']} bytes")
    print(f"  Overhead ratio: {enc['overhead_ratio']:.4f}")
    print(f"  Encryption time: {enc['encryption_time_ms']:.3f} ms")
    
    print("\nDecrypting weights...")
    recovered, timing = encryptor.decrypt_weights(enc, sk)
    print(f"  Decryption time: {timing['decryption_time_ms']:.3f} ms")
    
    # Verify integrity
    ok = all(np.allclose(recovered[i]["W"], fake_weights[i]["W"]) 
             for i in range(len(fake_weights)))
    print(f"  Weights match: {ok}")
    
    print("\nRunning benchmark (5 trials)...")
    bench = encryptor.benchmark(fake_weights, n_trials=5)
    print(f"  PQC encrypt: {bench['pqc_encrypt_ms_mean']:.3f} ± {bench['pqc_encrypt_ms_std']:.3f} ms")
    print(f"  PQC decrypt: {bench['pqc_decrypt_ms_mean']:.3f} ms")
    print(f"  Classical encrypt: {bench['classical_encrypt_ms_mean']:.3f} ms")
    print(f"  PQC overhead factor: {bench['pqc_overhead_factor']:.2f}x")
