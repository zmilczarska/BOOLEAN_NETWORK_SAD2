#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Any

import numpy as np


@dataclass
class BooleanFunction:
    """
    parents: ordered list of parent node names
    table: list of outputs (0/1), length 2^k where k=len(parents)
    """
    parents: List[str]
    table: List[int]


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _node_names(n: int) -> List[str]:
    return [f"X{i}" for i in range(1, n + 1)]


def _sample_parents(
    rng: np.random.Generator,
    nodes: List[str],
    child: str,
    max_parents: int,
    allow_self_parents: bool,
) -> List[str]:
    # Candidate parents are all nodes, optionally excluding the child itself
    candidates = nodes if allow_self_parents else [x for x in nodes if x != child]

    # Pick k uniformly from 0..max_parents
    k_max = min(max_parents, len(candidates))
    k = int(rng.integers(0, k_max + 1))

    if k == 0:
        return []

    # Choose k distinct parents, then keep them in a stable order for reproducibility
    parents = rng.choice(candidates, size=k, replace=False).tolist()
    parents.sort()
    return parents


def _random_truth_table(
    rng: np.random.Generator,
    k: int,
    p_one: float,
) -> List[int]:
    if k == 0:
        return [int(rng.random() < p_one)]
    size = 2 ** k
    return (rng.random(size) < p_one).astype(int).tolist()


def generate_one_network(
    rng: np.random.Generator,
    n: int,
    max_parents: int,
    allow_self_parents: bool,
    p_one: float,
) -> Dict[str, Any]:
    nodes = _node_names(n)

    parents_map: Dict[str, List[str]] = {}
    functions: Dict[str, BooleanFunction] = {}

    for child in nodes:
        parents = _sample_parents(
            rng=rng,
            nodes=nodes,
            child=child,
            max_parents=max_parents,
            allow_self_parents=allow_self_parents,
        )
        table = _random_truth_table(rng=rng, k=len(parents), p_one=p_one)

        parents_map[child] = parents
        functions[child] = BooleanFunction(parents=parents, table=table)

    # Ground-truth directed edges (parent -> child)
    edges = [(p, c) for c, ps in parents_map.items() for p in ps]
    edges.sort()

    payload = {
        "nodes": nodes,
        "parents": parents_map,
        "functions": {node: asdict(func) for node, func in functions.items()},
        "edges": edges,
        "metadata": {
            "n_nodes": n,
            "max_parents": max_parents,
            "allow_self_parents": allow_self_parents,
            "p_one": p_one,
        },
    }
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate random Boolean networks, save .JSON and index.csv."
    )
    parser.add_argument(
        "--out_dir",
        default="networks",
        help="Directory for networks and index.csv",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[5, 8, 10, 12, 16],
        help="List of network sizes to generate",
    )
    parser.add_argument(
        "--n_per_size",
        type=int,
        default=10,
        help="How many random networks to generate per size",
    )
    parser.add_argument(
        "--max_parents",
        type=int,
        default=3,
        help="Maximum number of parents per node",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed",
    )
    parser.add_argument(
        "--allow_self_parents",
        action="store_true",
        help="If set, nodes may include themselves as parents",
    )
    parser.add_argument(
        "--p_one",
        type=float,
        default=0.5,
        help="Probability of output=1 in truth tables (0.5 gives unbiased random functions)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _ensure_dir(args.out_dir)

    rng = np.random.default_rng(args.seed)

    index_path = os.path.join(args.out_dir, "index.csv")
    index_rows: List[Dict[str, Any]] = []

    # network_id naming scheme
    # Example: N8_R03 - size=8, replicate=3
    for n in args.sizes:
        if n <= 0:
            raise ValueError(f"Network size must be positive, got: {n}")
        for rep in range(args.n_per_size):
            network_id = f"N{n}_R{rep:02d}"
            filename = f"{network_id}.json"
            path_json = os.path.join(args.out_dir, filename)

            net = generate_one_network(
                rng=rng,
                n=n,
                max_parents=args.max_parents,
                allow_self_parents=args.allow_self_parents,
                p_one=args.p_one,
            )
            net["metadata"]["network_id"] = network_id
            net["metadata"]["seed"] = args.seed

            with open(path_json, "w", encoding="utf-8") as f:
                json.dump(net, f, indent=2)

            index_rows.append(
                {
                    "network_id": network_id,
                    "size": n,
                    "max_parents": args.max_parents,
                    "allow_self_parents": int(args.allow_self_parents),
                    "p_one": args.p_one,
                    "seed": args.seed,
                    "path_json": path_json,
                    "n_edges": len(net["edges"]),
                }
            )

    # index.csv 
    with open(index_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "network_id",
                "size",
                "max_parents",
                "allow_self_parents",
                "p_one",
                "seed",
                "path_json",
                "n_edges",
            ],
        )
        writer.writeheader()
        writer.writerows(index_rows)


if __name__ == "__main__":
    main()
