#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import os
from typing import List, Tuple, Optional


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _discover_sif_files(bnf_out_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(bnf_out_dir, "*.sif")))


def _split_dataset_id_and_score(sif_path: str) -> Tuple[str, str]:
    stem = os.path.basename(sif_path)[:-4]
    dataset_id, score = stem.rsplit("_", 1)
    return dataset_id, score.upper()


def _parse_sif_line(line: str) -> Optional[Tuple[str, str, str]]:
    line = line.strip()
    if not line or line.startswith("#"):
        return None

    parts = line.split()
    if len(parts) < 2:
        return None

    parent = parts[0]
    child = parts[-1]
    sign = parts[1] if len(parts) >= 3 and parts[1] in {"+", "-"} else ""

    return parent, child, sign


def _parse_sif_edges(sif_path: str) -> List[Tuple[str, str, str]]:
    edges: List[Tuple[str, str, str]] = []
    with open(sif_path, "r", encoding="utf-8") as f:
        for line in f:
            parsed = _parse_sif_line(line)
            if parsed is not None:
                edges.append(parsed)

    seen = set()
    unique: List[Tuple[str, str, str]] = []
    for e in edges:
        if e not in seen:
            seen.add(e)
            unique.append(e)
    return unique


def _write_edges_csv(out_csv: str, edges: List[Tuple[str, str, str]]) -> None:
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["parent", "child", "sign"])
        w.writerows(edges)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--bnf_out_dir", default="bnf_out")
    p.add_argument("--out_dir", default="parsed_networks")
    p.add_argument("--scores", nargs="*", default=[])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _ensure_dir(args.out_dir)

    score_filter = {s.upper() for s in args.scores} if args.scores else None
    sif_files = _discover_sif_files(args.bnf_out_dir)

    for sif_path in sif_files:
        dataset_id, score = _split_dataset_id_and_score(sif_path)
        if score_filter is not None and score not in score_filter:
            continue

        edges = _parse_sif_edges(sif_path)
        out_csv = os.path.join(args.out_dir, f"{dataset_id}_{score}_edges.csv")
        _write_edges_csv(out_csv, edges)


if __name__ == "__main__":
    main()
