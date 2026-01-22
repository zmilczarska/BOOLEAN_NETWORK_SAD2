# Boolean Network Inference Pipeline
This repository contains a complete pipeline for benchmarking Boolean Network inference algorithms (specifically BNFinder2). The pipeline consists of 7 stages: generating synthetic networks, simulating trajectories, preparing datasets, running inference, parsing results, calculating metrics, and visualizing the performance.

## Prerequisites
Python Dependencies
Install the required Python packages using pip:

```Bash
pip install numpy pandas matplotlib seaborn scipy
```
External Tools
This pipeline requires BNFinder2 (the bnf binary).

Download/Compile BNFinder2.

Ensure the bnf binary is accessible. You can place it in the root of this project or specify its path in Script 4.

## Pipeline Overview
The scripts are numbered 1 through 7 and should be executed in order.

## Reproduction Steps

Below are the exact commands used to reproduce the experiments in this repository.

### 1. Generate Synthetic Networks
```bash
python3 1_script_generate_boolean_networks.py \
  --allow_self_parents \
  --out_dir networks \
  --sizes 5 8 12 16 \
  --n_per_size 5 \
  --max_parents 3 \
  --seed 123
```

### 2. Simulate Trajectories
```bash
python3 2_script_simulate_trajectories.py \
  --networks_index networks/index.csv \
  --out_dir trajectories \
  --update_modes sync async \
  --n_trajectories 50 \
  --T 200 \
  --initial_state random \
  --seed 123
```
### 3. Build Datasets
```bash
python3 3_script_build_datasets_for_bnfinder.py \
  --trajectories_dir trajectories \
  --networks_index networks/index.csv \
  --out_dir datasets_bnf \
  --modes sync async \
  --gaps 1 3 5 8 \
  --mix_transient 0.1 0.3 0.5 0.7 0.9 \
  --series_per_dataset_list 10 25 50 \
  --timepoints_per_series_list 10 20 \
  --seed 123
```

### 4. Run BNFinder
Note: Update the --bnf_path argument to match your local installation path.

```bash
python3 4_script_run_bnfinder2_batch.py \
  --datasets_dir datasets_bnf \
  --out_dir bnf_out \
  --scores BDE MDL \
  --max_parents 3 \
  --bnf_path /home/students/bioinf/j/js433330/miniconda3/envs/bnf_env/bin/bnf \
  --n_jobs 4 \
  --bnf_cpu -1
```
### 5. Parse Outputs
```Bash
python3 5_script_parse_bnfinder_outputs.py \
  --bnf_out_dir bnf_out \
  --out_dir parsed_networks
```
### 6. Calculate Metrics
```Bash
python3 6_script_evaluate_metrics.py \
  --networks_index networks/index.csv \
  --datasets_dir datasets_bnf \
  --parsed_dir parsed_networks \
  --runs_csv bnf_out/runs.csv \
  --out_csv results/metrics.csv
```
### 7. Visualize Results
```Bash
python3 7_script_results_vizualization.py \
  --metrics results/metrics.csv \
  --write_summary \
  --dataset_size_plots
```

#### Metrics Explanation
* *F1 Score*: Harmonic mean of precision and recall (binary classification of edges).
* *Cosine Similarity*: Similarity between the flattened adjacency matrices of the Ground Truth and Inferred networks.
* *DeltaCon2*: A graph similarity metric based on node affinities (detects structural similarity beyond direct edge overlap).