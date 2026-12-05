"""
Diagnostic Script: Edge Homophily & Neighborhood Purity by Family.
Measures:
- Total edges per family in train_graph.pt
- Fraud homophily: P(y_v == 1 | y_u == 1, edge(u, v) in family)
- Non-fraud homophily: P(y_v == 0 | y_u == 0, edge(u, v) in family)
- Cross-label edge fraction (noise / heterophily)
"""

from pathlib import Path
import numpy as np
import torch

from scripts.graph.prepare_node_features import find_repo_root


def analyze_edge_homophily():
    repo_root = find_repo_root()
    train_graph = torch.load(repo_root / "data/graphs/train_graph.pt", weights_only=False)

    y = train_graph.y.cpu().numpy()
    edge_index = train_graph.edge_index.cpu().numpy()
    edge_type = train_graph.edge_type.cpu().numpy()
    family_mask = getattr(train_graph, "edge_family_mask", None)

    N = len(y)
    fraud_rate = float(np.mean(y))
    print("=" * 80)
    print(f"TRAIN GRAPH HOMOPHILY DIAGNOSTIC (N = {N:,}, Fraud Rate = {fraud_rate:.4%})")
    print("=" * 80)

    u = edge_index[0]
    v = edge_index[1]
    y_u = y[u]
    y_v = y[v]

    fraud_u = (y_u == 1)
    non_fraud_u = (y_u == 0)

    families = {
        0: "Similarity",
        1: "Temporal",
        2: "Cluster",
        3: "Anomaly",
    }

    for fam_id, fam_name in families.items():
        if family_mask is not None:
            mask = family_mask[:, fam_id].cpu().numpy()
        else:
            mask = (edge_type == fam_id)

        n_edges = int(np.sum(mask))
        if n_edges == 0:
            print(f"Family {fam_name}: 0 edges.")
            continue

        f_u = fraud_u & mask
        nf_u = non_fraud_u & mask

        fraud_homophily = float(np.mean(y_v[f_u])) if np.sum(f_u) > 0 else 0.0
        non_fraud_homophily = float(np.mean(1 - y_v[nf_u])) if np.sum(nf_u) > 0 else 0.0

        # Cross label rate (heterophily: connecting 0 to 1 or 1 to 0)
        cross_label_rate = float(np.mean(y_u[mask] != y_v[mask]))

        lift_over_random = fraud_homophily / max(fraud_rate, 1e-6)

        print(f"\nFamily [{fam_name}]:")
        print(f"  Total Directed Edges: {n_edges:,}")
        print(f"  Fraud Edges (u is fraud): {np.sum(f_u):,}")
        print(f"  Fraud Homophily P(v=1 | u=1): {fraud_homophily:.4%} (Lift vs Random: {lift_over_random:.2f}x)")
        print(f"  Non-Fraud Homophily P(v=0 | u=0): {non_fraud_homophily:.4%}")
        print(f"  Cross-Label Edge Fraction: {cross_label_rate:.4%}")


if __name__ == "__main__":
    analyze_edge_homophily()
