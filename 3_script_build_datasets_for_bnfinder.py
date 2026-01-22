#!/usr/bin/env python3
import argparse
import csv
import json
import os
import numpy as np

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def _load_network_index(index_csv):
    rows = []
    with open(index_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

def _load_meta(meta_path):
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)

def _parse_modes(modes):
    allowed = {"sync", "async"}
    norm = [m.strip().lower() for m in modes]
    out = []
    for m in norm:
        if m in allowed and m not in out:
            out.append(m)
    return out

# transient/attractor 

def _find_attractor_start_by_repeat(states):
    seen = {}
    for idx in range(states.shape[0] - 1, -1, -1):
        key = states[idx].tobytes()
        if key in seen:
            return idx
        seen[key] = idx
    return None

def _split_transient_attractor_indices(L, attractor_start):
    if attractor_start is None:
        attractor_start = int(np.floor(0.7 * L))
    attractor_start = max(0, min(attractor_start, L))
    
    transient_idx = np.arange(0, attractor_start, dtype=int)
    attractor_idx = np.arange(attractor_start, L, dtype=int)
    return transient_idx, attractor_idx

def _choose_timepoints_for_series(rng, traj_states, gap, timepoints_per_series, mix_transient):
    raw_T_plus_1 = traj_states.shape[0]
    cand_times = np.arange(0, raw_T_plus_1, gap, dtype=int)
    cand_states = traj_states[cand_times]
    Lcand = cand_states.shape[0]

    if Lcand < timepoints_per_series:
        raise ValueError(f"Trajectory too short after gap={gap}: have {Lcand}, need {timepoints_per_series}")

    attractor_start = _find_attractor_start_by_repeat(cand_states)
    transient_idx, attractor_idx = _split_transient_attractor_indices(Lcand, attractor_start)

    n_trans = int(round(mix_transient * timepoints_per_series))
    n_attr = timepoints_per_series - n_trans

    def sample_from(pool, k):
        if k <= 0 or pool.size == 0:
            return np.empty(0, dtype=int)
        if pool.size >= k:
            chosen = rng.choice(pool, size=k, replace=False)
            chosen.sort()
            return chosen
        return pool.copy()

    chosen_trans = sample_from(transient_idx, n_trans)
    chosen_attr = sample_from(attractor_idx, n_attr)

    chosen = np.concatenate([chosen_trans, chosen_attr]).astype(int)
    chosen.sort()

    if chosen.size < timepoints_per_series:
        remaining = np.setdiff1d(np.arange(Lcand, dtype=int), chosen, assume_unique=False)
        need = timepoints_per_series - chosen.size
        if remaining.size == 0:
            filler = rng.choice(np.arange(Lcand, dtype=int), size=need, replace=True)
        else:
            filler = rng.choice(remaining, size=need, replace=(remaining.size < need))
        filler.sort()
        chosen = np.concatenate([chosen, filler]).astype(int)
        chosen.sort()

    if chosen.size > timepoints_per_series:
        chosen = chosen[:timepoints_per_series]

    selected_times = cand_times[chosen]
    selected_states = traj_states[selected_times]
    return selected_states, selected_times

# BNFinder format

def _write_bnfinder_dbn_txt(out_txt, system_name, nodes_order, series_states):
    # series_states: (K, L, N) -> K series, L timepoints, N nodes
    K, L, N = series_states.shape
    
    experiments = []
    for s in range(K):
        for t in range(L):
            experiments.append(f"S{s}:{t}")

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(system_name + " " + " ".join(experiments) + "\n")
        for node_idx, node_name in enumerate(nodes_order):
            values = []
            for s in range(K):
                for t in range(L):
                    values.append(str(int(series_states[s, t, node_idx])))
            f.write(node_name + " " + " ".join(values) + "\n")

# Main

def parse_args():
    p = argparse.ArgumentParser(description="Build BNFinder2 DBN datasets.")
    p.add_argument("--trajectories_dir", default="trajectories")
    p.add_argument("--networks_index", default="networks/index.csv")
    p.add_argument("--out_dir", default="datasets_bnf")
    p.add_argument("--modes", nargs="+", default=["sync", "async"])
    p.add_argument("--gaps", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--mix_transient", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    p.add_argument("--series_per_dataset_list", nargs="+", type=int, default=[50])
    p.add_argument("--timepoints_per_series_list", nargs="+", type=int, default=[20])
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()

def main():
    args = parse_args()
    _ensure_dir(args.out_dir)

    modes = _parse_modes(args.modes)
    index_rows = _load_network_index(args.networks_index)
    master_rng = np.random.default_rng(args.seed)

    for row in index_rows:
        network_id = row["network_id"]

        for mode in modes:
            npz_path = os.path.join(args.trajectories_dir, f"{network_id}_{mode}.npz")
            meta_path = os.path.join(args.trajectories_dir, f"{network_id}_{mode}_meta.json")
            
            if not os.path.exists(npz_path) or not os.path.exists(meta_path):
                continue

            meta = _load_meta(meta_path)
            nodes_order = meta.get("nodes_order") or meta.get("nodes") or json.load(open(row["path_json"], encoding="utf-8"))["nodes"]
            
            data = np.load(npz_path)
            states_all = data["states"]  # (n_traj, T+1, N)
            n_traj = states_all.shape[0]

            for gap in args.gaps:
                for mix in args.mix_transient:
                    for S in args.series_per_dataset_list:
                        for L in args.timepoints_per_series_list:
                            
                            mix_pct = int(round(mix * 100))
                            dataset_id = f"{network_id}_{mode}_gap{gap}_mixT{mix_pct}_S{S}_L{L}"
                            out_txt = os.path.join(args.out_dir, f"{dataset_id}.txt")
                            out_json = os.path.join(args.out_dir, f"{dataset_id}.json")

                            derived_seed = int(master_rng.integers(0, 2**31 - 1))
                            rng = np.random.default_rng(derived_seed)

                            chosen_traj_ids = rng.choice(np.arange(n_traj), size=S, replace=True)
                            
                            series_states = np.zeros((S, L, len(nodes_order)), dtype=np.uint8)
                            series_map = []

                            for s_idx, traj_id in enumerate(chosen_traj_ids):
                                traj_states = states_all[traj_id]
                                
                                sel_states, sel_times = _choose_timepoints_for_series(
                                    rng, traj_states, gap, L, mix
                                )
                                series_states[s_idx, :, :] = sel_states
                                series_map.append({
                                    "series": f"S{s_idx}",
                                    "source_trajectory_index": int(traj_id),
                                    "selected_time_indices_original": sel_times.tolist(),
                                })

                            _write_bnfinder_dbn_txt(out_txt, network_id, nodes_order, series_states)

                            manifest = {
                                "dataset_id": dataset_id,
                                "network_id": network_id,
                                "mode": mode,
                                "gap": gap,
                                "mix_transient": mix,
                                "series_per_dataset": S,
                                "timepoints_per_series": L,
                                "base_seed": args.seed,
                                "source_trajectories_npz": npz_path,
                                "series_mapping": series_map,
                                "bnfinder_txt": out_txt,
                            }

                            with open(out_json, "w", encoding="utf-8") as f:
                                json.dump(manifest, f, indent=2)
                            

if __name__ == "__main__":
    main()