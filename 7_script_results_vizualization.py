#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def setup_plot_style():
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (14, 10)
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.dpi'] = 150

def load_and_prepare_data(filepath='results/metrics.csv'):
    df = pd.read_csv(filepath)
    
    # Calculate total observations (S * L)
    df['total_observations'] = df['series_per_dataset'] * df['timepoints_per_series']

    return df

def plot_gap_decision(df, out_dir):
    gap_results = df.groupby('gap').agg({
        'F1': 'mean',
        'cosine_sim_directed': 'mean',
        'deltacon2_undirected': 'mean'
    }).reset_index()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics = ['F1', 'cosine_sim_directed', 'deltacon2_undirected']
    colors = ['green', 'blue', 'orange']
    
    for idx, (metric, color) in enumerate(zip(metrics, colors)):
        ax = axes[idx]
        ax.plot(gap_results['gap'], gap_results[metric], 'o-', linewidth=3, markersize=10, color=color)
        
        # Max
        best_idx = gap_results[metric].idxmax()
        best_val = gap_results.loc[best_idx, metric]
        best_gap = gap_results.loc[best_idx, 'gap']
        
        ax.scatter([best_gap], [best_val], s=200, color='red', marker='*', zorder=5)
        ax.set_title(f'{metric} vs GAP\n(Best: {best_gap})')
        ax.set_xlabel('Sampling Gap')
        ax.grid(True, alpha=0.3)

    plt.suptitle('GAP decision', fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '1_gap_decision.png'), bbox_inches='tight')
    plt.close()

def plot_mix_decision(df, out_dir):
    mix_results = df.groupby('mix_transient').agg({
        'F1': 'mean',
        'cosine_sim_directed': 'mean',
        'deltacon2_undirected': 'mean'
    }).reset_index()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics = ['F1', 'cosine_sim_directed', 'deltacon2_undirected']
    colors = ['green', 'blue', 'orange']
    
    for idx, (metric, color) in enumerate(zip(metrics, colors)):
        ax = axes[idx]
        ax.plot(mix_results['mix_transient'], mix_results[metric], 's-', linewidth=3, markersize=10, color=color)
        
        # Max
        best_idx = mix_results[metric].idxmax()
        best_val = mix_results.loc[best_idx, metric]
        best_mix = mix_results.loc[best_idx, 'mix_transient']
        
        ax.scatter([best_mix], [best_val], s=200, color='red', marker='*', zorder=5)
        ax.set_title(f'{metric} vs Mix Transient\n(Best: {best_mix})')
        ax.set_xlabel('Mix Transient')
        ax.grid(True, alpha=0.3)

    plt.suptitle('mix_transient decision', fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '2_mix_transient_decision.png'), bbox_inches='tight')
    plt.close()

def plot_categorical_decision(df, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    metrics = ['F1', 'cosine_sim_directed', 'deltacon2_undirected']
    
    # Row 1: MODE
    for idx, metric in enumerate(metrics):
        ax = axes[0, idx]
        sns.barplot(data=df, x='mode', y=metric, ax=ax, palette=['skyblue', 'lightcoral'], capsize=.1, errorbar=None)
        ax.set_title(f'{metric} by Mode')
        
    # Row 2: SCORE
    for idx, metric in enumerate(metrics):
        ax = axes[1, idx]
        sns.barplot(data=df, x='score', y=metric, ax=ax, palette=['lightgreen', 'wheat'], capsize=.1, errorbar=None)
        ax.set_title(f'{metric} by Score')

    plt.suptitle('Mode and Scoring decision', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '3_mode_score_decision.png'), bbox_inches='tight')
    plt.close()

def plot_data_volume_decision(df, out_dir):
    if 'series_per_dataset' not in df.columns or 'timepoints_per_series' not in df.columns:
        return

    fig = plt.figure(figsize=(16, 8))
    
    # LEFT PLOT: HEATMAP S vs L
    ax1 = plt.subplot(1, 2, 1)
    
    # Pivot table for F1
    heatmap_data = df.groupby(['series_per_dataset', 'timepoints_per_series'])['F1'].mean().unstack()
    heatmap_data = heatmap_data.sort_index(ascending=False) # S on Y axis
    
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='viridis', ax=ax1, cbar_kws={'label': 'Mean F1 Score'})
    
    ax1.set_title('F1 Score vs S and L\n(Y Axis: Series, X Axis: Timepoints)', fontweight='bold')
    ax1.set_ylabel('Series per Dataset (S)')
    ax1.set_xlabel('Timepoints per Series (L)')
    
    ax2 = plt.subplot(1, 2, 2)
    
    vol_data = df.groupby('total_observations').agg({
        'F1': 'mean',
        'cosine_sim_directed': 'mean',
        'deltacon2_undirected': 'mean'
    }).reset_index()
    
    colors = ['green', 'blue', 'orange']
    metrics = ['F1', 'cosine_sim_directed', 'deltacon2_undirected']
    
    for metric, color in zip(metrics, colors):
        ax2.plot(vol_data['total_observations'], vol_data[metric], 'o-', label=metric, color=color, linewidth=2)
        
    ax2.set_title('Scaling of Results vs Total Observations\n(Total Obs = S * L)', fontweight='bold')
    ax2.set_xlabel('Total Observations')
    ax2.set_ylabel('Score')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle('data volume decision (Series vs Timepoints)', fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '4_data_volume_decision.png'), bbox_inches='tight')
    plt.close()

def plot_optimal_combinations(df, out_dir):
    group_cols = ['mode', 'score', 'gap', 'mix_transient', 'series_per_dataset', 'timepoints_per_series']
    group_cols = [c for c in group_cols if c in df.columns]
    
    combinations = df.groupby(group_cols).agg({
        'F1': 'mean',
        'cosine_sim_directed': 'mean',
        'deltacon2_undirected': 'mean'
    }).reset_index()
    
    combinations['composite_score'] = (
        combinations['F1'] * 0.5 +
        combinations['cosine_sim_directed'] * 0.25 +
        combinations['deltacon2_undirected'] * 0.25
    )
    
    # Sort and top 10
    top20 = combinations.sort_values('composite_score', ascending=False).head(10).copy()
    
    # Label for the plot
    top20['label'] = top20.apply(
        lambda x: f"{x['mode']}_{x['score']}_G{x['gap']}_M{x['mix_transient']}_S{x['series_per_dataset']}_L{x['timepoints_per_series']}", axis=1
    )
    
    # Prepare data for heatmap
    heatmap_metrics = ['F1', 'cosine_sim_directed', 'deltacon2_undirected', 'composite_score']
    plot_data = top20.set_index('label')[heatmap_metrics]
    
    norm_data = (plot_data - plot_data.min()) / (plot_data.max() - plot_data.min())
    
    plt.figure(figsize=(12, 12))
    sns.heatmap(norm_data, annot=plot_data, fmt='.3f', cmap='RdYlGn', cbar=False)
    plt.title('TOP 10 configuration', fontsize=16, fontweight='bold')
    plt.ylabel('')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '5_top_combinations.png'), bbox_inches='tight')
    plt.close()
    
    return top20.iloc[0] # Return the best configuration

def plot_final_recommendation(best_config, out_dir):
    fig = plt.figure(figsize=(14, 8))
    
    ax1 = plt.subplot(1, 2, 1)
    ax1.axis('off')
    
    text =  f"Recommended configuration:\n"
    text += f"1. MODE:              {best_config['mode'].upper()}\n"
    text += f"2. SCORING:           {best_config['score']}\n"
    text += f"3. GAP:               {best_config['gap']}\n"
    text += f"4. MIX TRANSIENT:     {best_config['mix_transient']}\n"
    text += f"5. DATA VOLUME:\n"
    text += f"   - Series (S):      {best_config['series_per_dataset']}\n"
    text += f"   - Timepoints (L):  {best_config['timepoints_per_series']}\n"
    text += f"   - Total Obs:       {best_config['series_per_dataset'] * best_config['timepoints_per_series']}\n\n"
    text += f"Composite Score:      {best_config['composite_score']:.3f}"
    
    ax1.text(0.1, 0.5, text, fontsize=16, fontfamily='monospace', va='center')
    
    ax2 = plt.subplot(1, 2, 2)
    
    metrics = ['F1 Score', 'Cosine Sim', 'DeltaCon2']
    values = [best_config['F1'], best_config['cosine_sim_directed'], best_config['deltacon2_undirected']]
    colors = ['green', 'blue', 'orange']
    
    bars = ax2.barh(metrics, values, color=colors, edgecolor='black')
    ax2.set_xlim(0, 1.0)
    ax2.set_title('PREDICTED RESULTS', fontweight='bold')
    
    for bar in bars:
        width = bar.get_width()
        ax2.text(width + 0.02, bar.get_y() + bar.get_height()/2, f'{width:.3f}', va='center', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '6_final_dashboard.png'), bbox_inches='tight')
    plt.close()

def main():
    
    setup_plot_style()
    out_dir = 'analysis_results_full_en'
    os.makedirs(out_dir, exist_ok=True)
    
    df = load_and_prepare_data('metrics.csv')
    if df is None: return
    
    plot_gap_decision(df, out_dir)
    plot_mix_decision(df, out_dir)
    plot_categorical_decision(df, out_dir)
    plot_data_volume_decision(df, out_dir)
    
    best_config = plot_optimal_combinations(df, out_dir)
    
    plot_final_recommendation(best_config, out_dir)
    
    
    print("\nBEST FOUND CONFIGURATION:")
    print(best_config)

if __name__ == '__main__':
    main()