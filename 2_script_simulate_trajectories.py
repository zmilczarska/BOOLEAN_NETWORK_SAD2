#!/usr/bin/env python3
import argparse
import csv
import json
import os
import numpy as np
from dataclasses import dataclass

@dataclass
class NodeRule:
    parents_idx: list
    table: np.ndarray

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def _parse_update_modes(modes):
    allowed = {"sync", "async"}
    norm = [m.strip().lower() for m in modes]
    out = []
    for m in norm:
        if m in allowed and m not in out:
            out.append(m)
    return out

def _load_network_index(index_csv):
    rows = []
    with open(index_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

def _load_network_json(path_json):
    with open(path_json, "r", encoding="utf-8") as f:
        return json.load(f)

def _compile_rules(net):
    nodes = net["nodes"]
    node_to_idx = {name: i for i, name in enumerate(nodes)}
    functions = net["functions"]

    rules = []
    for node in nodes:
        fn = functions[node]
        parents = fn["parents"]
        table = np.asarray(fn["table"], dtype=np.uint8)
        parents_idx = [node_to_idx[p] for p in parents]
        rules.append(NodeRule(parents_idx=parents_idx, table=table))

    return nodes, rules

def _initial_state(rng, n, spec):
    s = spec.strip().lower()
    if s == "random":
        return rng.integers(0, 2, size=n, dtype=np.uint8)
    if s == "zeros":
        return np.zeros(n, dtype=np.uint8)
    if s == "ones":
        return np.ones(n, dtype=np.uint8)
    
    return np.fromiter((int(ch) for ch in s), dtype=np.uint8, count=n)

def _eval_truth_table(parent_vals, table):
    k = parent_vals.size
    if k == 0:
        return np.uint8(table[0])
    idx = 0
    for i in range(k):
        idx = (idx << 1) | int(parent_vals[i])
    return np.uint8(table[idx])

# Simulation

def simulate_sync(rng, rules, n_traj, T, init_spec):
    N = len(rules)
    states = np.zeros((n_traj, T + 1, N), dtype=np.uint8)

    for r in range(n_traj):
        x = _initial_state(rng, N, init_spec)
        states[r, 0, :] = x
        for t in range(T):
            x_next = np.empty_like(x)
            for i, rule in enumerate(rules):
                parent_vals = x[rule.parents_idx] if rule.parents_idx else np.empty(0, dtype=np.uint8)
                x_next[i] = _eval_truth_table(parent_vals, rule.table)
            x = x_next
            states[r, t + 1, :] = x

    return states

def simulate_async(rng, rules, n_traj, T, init_spec):
    N = len(rules)
    states = np.zeros((n_traj, T + 1, N), dtype=np.uint8)
    updated_node = np.zeros((n_traj, T * N), dtype=np.int16)

    for r in range(n_traj):
        x = _initial_state(rng, N, init_spec)
        states[r, 0, :] = x

        micro_idx = 0
        for t_macro in range(T):
            for _ in range(N):
                j = int(rng.integers(0, N))
                updated_node[r, micro_idx] = j
                micro_idx += 1

                rule = rules[j]
                parent_vals = x[rule.parents_idx] if rule.parents_idx else np.empty(0, dtype=np.uint8)
                x[j] = _eval_truth_table(parent_vals, rule.table)

            states[r, t_macro + 1, :] = x

    return states, updated_node

def parse_args():
    p = argparse.ArgumentParser(description="Simulate trajectories for Boolean networks.")
    p.add_argument("--networks_index", default="networks/index.csv")
    p.add_argument("--out_dir", default="trajectories")
    p.add_argument("--update_modes", nargs="+", default=["sync", "async"])
    p.add_argument("--n_trajectories", type=int, default=50)
    p.add_argument("--T", type=int, default=200)
    p.add_argument("--initial_state", default="random")
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()

def main():
    args = parse_args()
    modes = _parse_update_modes(args.update_modes)
    _ensure_dir(args.out_dir)

    index_rows = _load_network_index(args.networks_index)
    master_rng = np.random.default_rng(args.seed)

    for row in index_rows:
        network_id = row["network_id"]
        path_json = row["path_json"]
        
        net = _load_network_json(path_json)
        nodes, rules = _compile_rules(net)
        N = len(nodes)

        _ = _initial_state(np.random.default_rng(0), N, args.initial_state)

        for mode in modes:
            derived_seed = int(master_rng.integers(0, 2**31 - 1))
            rng = np.random.default_rng(derived_seed)

            out_npz = os.path.join(args.out_dir, f"{network_id}_{mode}.npz")
            out_meta = os.path.join(args.out_dir, f"{network_id}_{mode}_meta.json")

            if mode == "sync":
                states = simulate_sync(rng, rules, args.n_trajectories, args.T, args.initial_state)
                np.savez_compressed(out_npz, states=states)
                meta = {
                    "network_id": network_id,
                    "mode": mode,
                    "N": N,
                    "T": args.T,
                    "n_trajectories": args.n_trajectories,
                    "output_npz": out_npz,
                }

            elif mode == "async":
                states, updated_node = simulate_async(rng, rules, args.n_trajectories, args.T, args.initial_state)
                np.savez_compressed(out_npz, states=states, updated_node=updated_node)
                meta = {
                    "network_id": network_id,
                    "mode": mode,
                    "N": N,
                    "T": args.T,
                    "n_trajectories": args.n_trajectories,
                    "output_npz": out_npz,
                }
            
            with open(out_meta, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()