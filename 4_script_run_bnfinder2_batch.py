#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import shlex
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _normalize_scores(scores: List[str]) -> List[str]:
    out: List[str] = []
    for s in scores:
        s2 = s.strip().upper()
        if s2 not in out:
            out.append(s2)
    return out


def _list_dataset_txts(datasets_dir: str) -> List[str]:
    files = []
    for name in os.listdir(datasets_dir):
        if name.lower().endswith(".txt"):
            files.append(os.path.join(datasets_dir, name))
    files.sort()
    return files


def _dataset_id_from_path(path_txt: str) -> str:
    return os.path.splitext(os.path.basename(path_txt))[0]


def _resolve_bnf_path(bnf_path_arg: str) -> str:
    if os.path.sep in bnf_path_arg:
        return bnf_path_arg
    return shutil.which(bnf_path_arg) or bnf_path_arg


def _write_runs_csv_row(runs_csv: str, row: Dict[str, str]) -> None:
    is_new = not os.path.exists(runs_csv)
    fieldnames = [
        "dataset_id",
        "dataset_path",
        "score",
        "command",
        "return_code",
        "runtime_seconds",
        "out_sif",
        "out_txt",
        "out_log",
    ]
    with open(runs_csv, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if is_new:
            w.writeheader()
        w.writerow(row)


@dataclass(frozen=True)
class Job:
    dataset_path: str
    dataset_id: str
    score: str
    out_sif: str
    out_txt: str
    out_log: str


def _build_command(
    bnf_path: str,
    dataset_path: str,
    score: str,
    max_parents: int,
    out_sif: str,
    out_txt: str,
    verbose: bool,
    bnf_cpu: int,
    allow_self_loops: bool,
) -> List[str]:
    cmd = [bnf_path, "-e", dataset_path, "-l", str(max_parents), "-n", out_sif, "-t", out_txt]
    if score != "BDE":
        cmd += ["-s", score]
    if allow_self_loops:
        cmd.append("-g")
    if verbose:
        cmd.append("-v")
    if bnf_cpu:
        cmd += ["-k", str(bnf_cpu)]
    return cmd


def _run_one_job(
    job: Job,
    bnf_path: str,
    max_parents: int,
    verbose: bool,
    bnf_cpu: int,
    allow_self_loops: bool,
) -> Dict[str, str]:
    cmd_list = _build_command(
        bnf_path,
        job.dataset_path,
        job.score,
        max_parents,
        job.out_sif,
        job.out_txt,
        verbose,
        bnf_cpu,
        allow_self_loops,
    )

    cmd_str = " ".join(shlex.quote(x) for x in cmd_list)

    start = time.perf_counter()
    proc = subprocess.run(cmd_list, capture_output=True, text=True)
    runtime = time.perf_counter() - start

    with open(job.out_log, "w", encoding="utf-8") as f:
        f.write(cmd_str + "\n\n")
        f.write(proc.stdout or "")
        f.write("\n")
        f.write(proc.stderr or "")

    return {
        "dataset_id": job.dataset_id,
        "dataset_path": job.dataset_path,
        "score": job.score,
        "command": cmd_str,
        "return_code": str(proc.returncode),
        "runtime_seconds": f"{runtime:.6f}",
        "out_sif": job.out_sif,
        "out_txt": job.out_txt,
        "out_log": job.out_log,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets_dir", default="datasets_bnf")
    p.add_argument("--out_dir", default="bnf_out")
    p.add_argument("--scores", nargs="+", default=["BDE", "MDL"])
    p.add_argument("--max_parents", type=int, default=3)
    p.add_argument("--bnf_path", default="bnf")
    p.add_argument("--n_jobs", type=int, default=1)
    p.add_argument("--bnf_cpu", type=int, default=0)
    p.add_argument("--allow_self_loops", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _ensure_dir(args.out_dir)

    scores = _normalize_scores(args.scores)
    bnf_path = _resolve_bnf_path(args.bnf_path)
    dataset_paths = _list_dataset_txts(args.datasets_dir)

    runs_csv = os.path.join(args.out_dir, "runs.csv")

    jobs: List[Job] = []
    for ds_path in dataset_paths:
        dataset_id = _dataset_id_from_path(ds_path)
        for score in scores:
            jobs.append(
                Job(
                    ds_path,
                    dataset_id,
                    score,
                    os.path.join(args.out_dir, f"{dataset_id}_{score}.sif"),
                    os.path.join(args.out_dir, f"{dataset_id}_{score}.txt"),
                    os.path.join(args.out_dir, f"{dataset_id}_{score}.log"),
                )
            )

    with ThreadPoolExecutor(max_workers=args.n_jobs) as ex:
        futures = [
            ex.submit(
                _run_one_job,
                job,
                bnf_path,
                args.max_parents,
                args.verbose,
                args.bnf_cpu,
                args.allow_self_loops,
            )
            for job in jobs
        ]
        for fut in as_completed(futures):
            _write_runs_csv_row(runs_csv, fut.result())


if __name__ == "__main__":
    main()
