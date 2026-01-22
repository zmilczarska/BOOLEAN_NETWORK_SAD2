#!/usr/bin/env python3
"""
script_evaluate_reconstruction.py

Purpose
-------
Compare inferred edges to ground-truth edges and compute multiple structure distances / similarities.

Reads:
- Ground truth networks: networks/*.json referenced by networks/index.csv
- Dataset manifests: datasets_bnf/{dataset_id}.json
- Parsed predictions: parsed_networks/{dataset_id}_{score}_edges.csv
- (optional) BNFinder runtime index: bnf_out/runs.csv

Writes:
- results/metrics.csv with one row per run.

Metrics reported:
Strict directed set metrics
- TP/FP/FN, precision/recall/F1 (strict directed match)
- Jaccard similarity over directed edge sets
- SHD where reversals count as 1 edit
- n_reversed (diagnostic)

Matrix-based similarities (node-aligned adjacency matrices, binary)
- cosine_sim_directed: cosine similarity between vectorized directed adjacencies
- matrix_sim_directed: normalized Frobenius similarity between directed adjacencies
- deltacon2_undirected: DeltaCon2 similarity on undirected version of graphs (symmetrized)

Notes on DeltaCon2
------------------
DeltaCon was proposed for (primarily) undirected graphs. Here we compute DeltaCon2 on
symmetrized adjacency matrices (A_und = 1 if either direction exists).

Empty predictions:
- If the parsed edge list file exists but has only header => 0 predicted edges.

Dependencies:
- Requires numpy.
- Uses scipy (optional) for faster sparse solves when graphs are large; otherwise falls back to dense solves.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from typing import Dict, List, Set, Tuple, Any, Optional

import numpy as np

Edge = Tuple[str, str]


# -------------------------
# Helpers: IO
# -------------------------

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_network_index(networks_index: str) -> Dict[str, str]:
    """
    Returns mapping: network_id -> path_json
    """
    if not os.path.exists(networks_index):
        raise FileNotFoundError(f"Missing networks index: {networks_index}")

    out: Dict[str, str] = {}
    with open(networks_index, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames:
            raise ValueError("networks_index has no header row")
        if "network_id" not in rdr.fieldnames or "path_json" not in rdr.fieldnames:
            raise ValueError("networks_index must include columns: network_id, path_json")
        for row in rdr:
            out[row["network_id"]] = row["path_json"]
    return out


def _load_ground_truth_edges(network_json_path: str) -> Set[Edge]:
    net = _read_json(network_json_path)
    edges = net.get("edges", [])
    return {(str(p), str(c)) for p, c in edges}


def _load_dataset_manifest(datasets_dir: str, dataset_id: str) -> Dict[str, Any]:
    path = os.path.join(datasets_dir, f"{dataset_id}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing dataset manifest JSON: {path}")
    return _read_json(path)


# -------------------------
# Parsing predicted edges (from parsed_networks)
# -------------------------

def _discover_parsed_edges(parsed_dir: str) -> List[Tuple[str, str, str]]:
    """
    Discover parsed edge CSVs:
      parsed_networks/{dataset_id}_{score}_edges.csv

    Returns list of (dataset_id, score, path_csv)
    """
    pattern = os.path.join(parsed_dir, "*_edges.csv")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No *_edges.csv files found in: {parsed_dir}")

    runs: List[Tuple[str, str, str]] = []
    for p in paths:
        base = os.path.basename(p)
        if not base.endswith("_edges.csv"):
            continue
        stem = base[:-10]  # remove "_edges.csv"
        if "_" not in stem:
            continue
        dataset_id, score = stem.rsplit("_", 1)
        runs.append((dataset_id, score.upper(), p))
    return runs


def _read_edges_csv(path_csv: str) -> Set[Edge]:
    """
    Read edge list CSV with header: parent,child,sign
    sign is ignored for evaluation unless you want signed evaluation later.
    """
    edges: Set[Edge] = set()
    with open(path_csv, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        # tolerate missing sign column
        if not rdr.fieldnames or "parent" not in rdr.fieldnames or "child" not in rdr.fieldnames:
            raise ValueError(f"Edge CSV missing required columns parent,child: {path_csv}")
        for row in rdr:
            parent = (row.get("parent") or "").strip()
            child = (row.get("child") or "").strip()
            if parent and child:
                edges.add((parent, child))
    return edges


# -------------------------
# Optional: runtime join from runs.csv
# -------------------------

def _load_runtime_index(runs_csv: str) -> Dict[Tuple[str, str], Dict[str, str]]:
    """
    Map (dataset_id, score) -> row from bnf_out/runs.csv
    """
    if not runs_csv or not os.path.exists(runs_csv):
        return {}

    out: Dict[Tuple[str, str], Dict[str, str]] = {}
    with open(runs_csv, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames:
            return out
        # Expect at least dataset_id and score columns (from our batch script)
        if "dataset_id" not in rdr.fieldnames or "score" not in rdr.fieldnames:
            return out
        for row in rdr:
            key = (row["dataset_id"], row["score"].upper())
            out[key] = row
    return out


# -------------------------
# Metrics (set-based)
# -------------------------

def _precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _jaccard(E: Set[Edge], P: Set[Edge]) -> float:
    union = len(E | P)
    if union == 0:
        return 1.0
    return len(E & P) / union


def _reversals(E: Set[Edge], P: Set[Edge]) -> int:
    E_rev = {(v, u) for (u, v) in E}
    # predicted edge is a reversal if it matches the reverse of a GT edge and is not itself a GT edge
    return len({e for e in P if (e in E_rev) and (e not in E)})


def _shd_with_reversals(E: Set[Edge], P: Set[Edge]) -> int:
    rev = _reversals(E, P)
    fp = len(P - E) - rev
    fn = len(E - P) - rev
    return fp + fn + rev


# -------------------------
# Metrics (matrix-based)
# -------------------------

def _node_list(gt_edges: Set[Edge], pred_edges: Set[Edge]) -> List[str]:
    nodes = set()
    for u, v in gt_edges:
        nodes.add(u); nodes.add(v)
    for u, v in pred_edges:
        nodes.add(u); nodes.add(v)
    return sorted(nodes)


def _adjacency_matrix(edges: Set[Edge], nodes: List[str], directed: bool = True) -> np.ndarray:
    """
    Binary adjacency matrix A where A[i,j]=1 if nodes[i]->nodes[j] edge exists.

    If directed=False, edges are treated as undirected: both A[i,j] and A[j,i] set to 1.
    """
    n = len(nodes)
    idx = {name: i for i, name in enumerate(nodes)}
    A = np.zeros((n, n), dtype=np.float64)
    for u, v in edges:
        if u not in idx or v not in idx:
            continue
        i, j = idx[u], idx[v]
        A[i, j] = 1.0
        if not directed:
            A[j, i] = 1.0
    return A


def _cosine_similarity(A: np.ndarray, B: np.ndarray) -> float:
    """
    Cosine similarity between vectorized matrices (flattened).
    If both are all-zero, returns 1.0.
    """
    a = A.reshape(-1)
    b = B.reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _matrix_similarity_frobenius(A: np.ndarray, B: np.ndarray) -> float:
    """
    Normalized Frobenius similarity:
      sim = 1 - ||A-B||_F / (||A||_F + ||B||_F)
    If both are all-zero, returns 1.0.
    """
    nA = float(np.linalg.norm(A, ord="fro"))
    nB = float(np.linalg.norm(B, ord="fro"))
    if nA == 0.0 and nB == 0.0:
        return 1.0
    denom = nA + nB
    if denom == 0.0:
        return 1.0
    diff = float(np.linalg.norm(A - B, ord="fro"))
    sim = 1.0 - (diff / denom)
    # numerical safety
    if sim < -1e-12:
        sim = -1e-12
    if sim > 1.0 + 1e-12:
        sim = 1.0 + 1e-12
    return float(sim)


def _deltacon2_similarity_undirected(A1: np.ndarray, A2: np.ndarray) -> float:
    """
    DeltaCon2 similarity (approx) on undirected adjacency matrices.

    Steps:
    - Compute degrees D, choose epsilon = 1 / (1 + max_degree)
    - Affinity matrix S = (I + eps^2 D - eps A)^(-1)
    - Matusita distance: d = sqrt(sum((sqrt(S1)-sqrt(S2))^2))
    - similarity = 1 / (1 + d)

    For large graphs, attempts sparse solve via scipy if available.
    """
    if A1.shape != A2.shape:
        raise ValueError("DeltaCon2: A1 and A2 must have same shape")

    n = A1.shape[0]
    if n == 0:
        return 1.0

    # Ensure undirected (symmetrized binary)
    U1 = ((A1 + A1.T) > 0).astype(np.float64)
    U2 = ((A2 + A2.T) > 0).astype(np.float64)

    deg1 = U1.sum(axis=1)
    deg2 = U2.sum(axis=1)
    max_deg = float(max(deg1.max(initial=0.0), deg2.max(initial=0.0)))
    eps = 1.0 / (1.0 + max_deg) if max_deg > 0.0 else 1.0

    I = np.eye(n, dtype=np.float64)
    M1 = I + (eps ** 2) * np.diag(deg1) - eps * U1
    M2 = I + (eps ** 2) * np.diag(deg2) - eps * U2

    # Solve M * S = I => S = M^{-1}
    # Dense is simplest; sparse is better for large n (if scipy present).
    S1: Optional[np.ndarray] = None
    S2: Optional[np.ndarray] = None

    # Heuristic: use sparse if big and scipy available
    use_sparse = (n >= 800)

    if use_sparse:
        try:
            import scipy.sparse as sp
            import scipy.sparse.linalg as spla

            M1s = sp.csr_matrix(M1)
            M2s = sp.csr_matrix(M2)

            # Compute full inverse is expensive; DeltaCon commonly uses solving for identity columns.
            # This still costs, but sparse can help. We solve for all columns in a loop.
            S1 = np.zeros((n, n), dtype=np.float64)
            S2 = np.zeros((n, n), dtype=np.float64)
            for k in range(n):
                e = np.zeros(n, dtype=np.float64)
                e[k] = 1.0
                x1 = spla.spsolve(M1s, e)
                x2 = spla.spsolve(M2s, e)
                S1[:, k] = x1
                S2[:, k] = x2
        except Exception:
            # fall back to dense
            S1 = None
            S2 = None

    if S1 is None or S2 is None:
        # Dense solve (may be slow for large n)
        S1 = np.linalg.solve(M1, I)
        S2 = np.linalg.solve(M2, I)

    # Clamp to avoid tiny negative values due to numerical issues
    S1 = np.clip(S1, 0.0, None)
    S2 = np.clip(S2, 0.0, None)

    d = float(np.linalg.norm(np.sqrt(S1) - np.sqrt(S2), ord="fro"))
    return float(1.0 / (1.0 + d))


# -------------------------
# CLI + main
# -------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate inferred networks vs ground truth.")
    p.add_argument("--networks_index", default="networks/index.csv", help="Path to networks index CSV.")
    p.add_argument("--datasets_dir", default="datasets_bnf", help="Directory with dataset manifests (*.json).")
    p.add_argument("--parsed_dir", default="parsed_networks", help="Directory with parsed edge lists (*_edges.csv).")
    p.add_argument("--out_csv", default="results/metrics.csv", help="Output CSV path for metrics.")
    p.add_argument("--runs_csv", default="", help="Optional: bnf_out/runs.csv to join runtime/return code.")
    p.add_argument("--scores", nargs="*", default=[], help="Optional filter: only evaluate these scores (e.g. BDE MDL).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _ensure_dir(os.path.dirname(args.out_csv) or ".")

    score_filter = {s.upper() for s in args.scores} if args.scores else None

    network_map = _load_network_index(args.networks_index)
    runtime_index = _load_runtime_index(args.runs_csv)

    runs = _discover_parsed_edges(args.parsed_dir)

    rows_out: List[Dict[str, Any]] = []
    for dataset_id, score, edges_csv in runs:
        if score_filter is not None and score not in score_filter:
            continue

        manifest = _load_dataset_manifest(args.datasets_dir, dataset_id)
        network_id = manifest["network_id"]
        if network_id not in network_map:
            raise KeyError(f"network_id '{network_id}' not in networks_index")

        gt_edges = _load_ground_truth_edges(network_map[network_id])
        pred_edges = _read_edges_csv(edges_csv)

        # --- set-based metrics (directed) ---
        tp = len(gt_edges & pred_edges)
        fp = len(pred_edges - gt_edges)
        fn = len(gt_edges - pred_edges)

        prec, rec, f1 = _precision_recall_f1(tp, fp, fn)
        jac = _jaccard(gt_edges, pred_edges)
        rev = _reversals(gt_edges, pred_edges)
        shd = _shd_with_reversals(gt_edges, pred_edges)

        # --- matrix-based metrics ---
        nodes = _node_list(gt_edges, pred_edges)
        A_gt_dir = _adjacency_matrix(gt_edges, nodes, directed=True)
        A_pr_dir = _adjacency_matrix(pred_edges, nodes, directed=True)

        cosine_sim = _cosine_similarity(A_gt_dir, A_pr_dir)
        matrix_sim = _matrix_similarity_frobenius(A_gt_dir, A_pr_dir)
        deltacon2 = _deltacon2_similarity_undirected(A_gt_dir, A_pr_dir)

        rt_row = runtime_index.get((dataset_id, score), {})
        runtime_s = rt_row.get("runtime_seconds", "")
        return_code = rt_row.get("return_code", "")

        rows_out.append({
            "dataset_id": dataset_id,
            "network_id": network_id,
            "mode": manifest.get("mode", ""),
            "gap": manifest.get("gap", ""),
            "mix_transient": manifest.get("mix_transient", ""),
            "series_per_dataset": manifest.get("series_per_dataset", ""),
            "timepoints_per_series": manifest.get("timepoints_per_series", ""),
            "score": score,

            "n_nodes_union": len(nodes),

            "n_gt_edges": len(gt_edges),
            "n_pred_edges": len(pred_edges),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": f"{prec:.6f}",
            "recall": f"{rec:.6f}",
            "F1": f"{f1:.6f}",

            "jaccard": f"{jac:.6f}",
            "n_reversed": rev,
            "SHD": shd,

            "cosine_sim_directed": f"{cosine_sim:.6f}",
            "matrix_sim_directed": f"{matrix_sim:.6f}",
            "deltacon2_undirected": f"{deltacon2:.6f}",

            "runtime_seconds": runtime_s,
            "return_code": return_code,

            "pred_edges_csv": edges_csv,
        })

    if not rows_out:
        raise RuntimeError("No runs evaluated. Check --parsed_dir and --scores filter.")

    fieldnames = [
        "dataset_id", "network_id", "mode", "gap", "mix_transient", "series_per_dataset", "timepoints_per_series", "score",
        "n_nodes_union",
        "n_gt_edges", "n_pred_edges", "TP", "FP", "FN", "precision", "recall", "F1",
        "jaccard", "n_reversed", "SHD",
        "cosine_sim_directed", "matrix_sim_directed", "deltacon2_undirected",
        "runtime_seconds", "return_code",
        "pred_edges_csv",
    ]

    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    print(f"[OK] Wrote metrics for {len(rows_out)} runs to: {args.out_csv}")


if __name__ == "__main__":
    main()
