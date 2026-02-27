"""
UNSW-NB15 Style IoT Dataset Simulator
Generates realistic network traffic features with attack labels.
Use real UNSW-NB15 CSV if available — drop it in this folder as 'unsw_nb15.csv'
"""

import numpy as np
import pandas as pd
import os

FEATURE_NAMES = [
    "dur", "proto", "service", "state",
    "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt",
    "sjit", "djit", "swin", "stcpb", "dtcpb",
    "dwin", "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth",
    "response_body_len", "ct_srv_src", "ct_state_ttl",
    "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd",
    "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports"
]

ATTACK_TYPES = {
    0: "Normal",
    1: "DoS",
    2: "Probe",
    3: "R2L",
    4: "U2R"
}

def generate_synthetic_dataset(n_samples=10000, n_features=42, random_state=42):
    """
    Generate synthetic IoT network traffic data mimicking UNSW-NB15 distribution.
    Returns DataFrame with features + label.
    """
    np.random.seed(random_state)
    
    # Class distribution: ~60% normal, rest attacks
    class_probs = [0.60, 0.20, 0.10, 0.06, 0.04]
    labels = np.random.choice(5, size=n_samples, p=class_probs)
    
    X = np.zeros((n_samples, n_features))
    
    # Normal traffic — lower byte counts, predictable TTL
    normal_mask = labels == 0
    n_normal = normal_mask.sum()
    X[normal_mask] = np.random.randn(n_normal, n_features) * 0.5
    X[normal_mask, 6] = np.abs(np.random.exponential(500, n_normal))   # sbytes
    X[normal_mask, 7] = np.abs(np.random.exponential(300, n_normal))   # dbytes
    X[normal_mask, 9] = np.random.choice([64, 128, 255], n_normal)     # sttl
    X[normal_mask, 8] = np.abs(np.random.normal(50, 20, n_normal))     # rate

    # DoS — high packet rate, large byte counts
    dos_mask = labels == 1
    n_dos = dos_mask.sum()
    X[dos_mask] = np.random.randn(n_dos, n_features) * 1.5 + 2
    X[dos_mask, 4] = np.abs(np.random.exponential(5000, n_dos))        # spkts
    X[dos_mask, 6] = np.abs(np.random.exponential(50000, n_dos))       # sbytes
    X[dos_mask, 8] = np.abs(np.random.normal(500, 100, n_dos))         # rate

    # Probe — scanning behavior, small packets
    probe_mask = labels == 2
    n_probe = probe_mask.sum()
    X[probe_mask] = np.random.randn(n_probe, n_features) * 1.0 + 1
    X[probe_mask, 4] = np.abs(np.random.normal(3, 1, n_probe))         # spkts
    X[probe_mask, 6] = np.abs(np.random.normal(100, 30, n_probe))      # sbytes
    X[probe_mask, 8] = np.abs(np.random.normal(10, 5, n_probe))        # rate

    # R2L — remote to local, varied
    r2l_mask = labels == 3
    n_r2l = r2l_mask.sum()
    X[r2l_mask] = np.random.randn(n_r2l, n_features) * 0.8 + 1.5
    
    # U2R — privilege escalation, low count
    u2r_mask = labels == 4
    n_u2r = u2r_mask.sum()
    X[u2r_mask] = np.random.randn(n_u2r, n_features) * 1.2 + 0.5

    # Add correlations between features (realistic)
    X[:, 8] = X[:, 4] * np.random.uniform(0.8, 1.2, n_samples)  # rate ~ spkts
    X[:, 12] = X[:, 7] / (X[:, 0] + 1e-6)                       # dload = dbytes/dur
    
    # Clip to realistic ranges
    X = np.clip(X, -10, 10000)
    
    # Binary label: 0 = Normal, 1 = Attack
    binary_labels = (labels > 0).astype(int)
    
    cols = [f"f{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["label"] = binary_labels
    df["attack_type"] = [ATTACK_TYPES[l] for l in labels]
    
    return df


def load_or_generate(path="data/unsw_nb15.csv", n_samples=10000):
    """Load real dataset if exists, otherwise generate synthetic."""
    real_path = os.path.join(os.path.dirname(__file__), "unsw_nb15.csv")
    if os.path.exists(real_path):
        print(f"[DATA] Loading real UNSW-NB15 dataset from {real_path}")
        df = pd.read_csv(real_path)
        return df
    else:
        print(f"[DATA] Generating synthetic IoT dataset ({n_samples} samples)...")
        df = generate_synthetic_dataset(n_samples=n_samples)
        save_path = os.path.join(os.path.dirname(__file__), "synthetic_iot.csv")
        df.to_csv(save_path, index=False)
        print(f"[DATA] Saved to {save_path}")
        return df


def partition_for_federated(df, n_clients=5, iid=True, random_state=42):
    """
    Split dataset across federated clients.
    iid=True: uniform random split
    iid=False: non-IID (each client gets skewed class distribution)
    """
    np.random.seed(random_state)
    n = len(df)
    indices = np.arange(n)
    
    if iid:
        np.random.shuffle(indices)
        splits = np.array_split(indices, n_clients)
    else:
        # Non-IID: sort by label, then interleave
        sorted_idx = df["label"].argsort().values
        splits = [sorted_idx[i::n_clients] for i in range(n_clients)]
    
    clients = []
    for i, split in enumerate(splits):
        client_df = df.iloc[split].reset_index(drop=True)
        clients.append(client_df)
        print(f"  Client {i}: {len(client_df)} samples | "
              f"Attack rate: {client_df['label'].mean():.2%}")
    
    return clients


if __name__ == "__main__":
    df = load_or_generate()
    print(f"\nDataset shape: {df.shape}")
    print(f"Class distribution:\n{df['attack_type'].value_counts()}")
    
    print("\nPartitioning for 5 federated clients (IID):")
    clients = partition_for_federated(df, n_clients=5)
