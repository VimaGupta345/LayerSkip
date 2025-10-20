#!/usr/bin/env python3
"""
Visualize LayerSkip benchmark results
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def parse_benchmark_file(filepath):
    """Parse the benchmark JSON file which contains multiple concatenated JSON objects"""
    with open(filepath, 'r') as f:
        content = f.read()

    # Parse multiple JSON objects from the file
    decoder = json.JSONDecoder()
    objects = []
    idx = 0
    while idx < len(content):
        content_slice = content[idx:].lstrip()
        if not content_slice:
            break
        try:
            obj, end_idx = decoder.raw_decode(content_slice)
            objects.append(obj)
            idx += len(content[idx:]) - len(content_slice) + end_idx
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON at position {idx}: {e}")
            break

    if len(objects) >= 4:
        return {
            'model_config': objects[0],
            'benchmark_config': objects[1],
            'generation_config': objects[2],
            'metrics': objects[3]
        }
    else:
        raise ValueError(f"Expected 4 JSON objects, found {len(objects)}")

def create_visualizations(results, output_dir):
    """Create comprehensive visualizations of benchmark results"""
    metrics = results['metrics']
    model_config = results['model_config']
    gen_config = results['generation_config']

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))

    # 1. ROUGE Scores Comparison
    ax1 = plt.subplot(2, 3, 1)
    rouge_scores = metrics['predicted_text']
    rouge_names = ['ROUGE-L', 'ROUGE-1', 'ROUGE-2', 'ROUGE-3']
    rouge_values = [
        rouge_scores['rouge-l'],
        rouge_scores['rouge-1'],
        rouge_scores['rouge-2'],
        rouge_scores['rouge-3']
    ]
    bars1 = ax1.bar(rouge_names, rouge_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    ax1.set_ylabel('Score')
    ax1.set_title('ROUGE Scores', fontweight='bold')
    ax1.set_ylim(0, max(rouge_values) * 1.2)
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=9)
    ax1.grid(axis='y', alpha=0.3)

    # 2. BLEU and Exact Match
    ax2 = plt.subplot(2, 3, 2)
    quality_metrics = ['BLEU Score', 'Edit Distance']
    quality_values = [
        rouge_scores['bleu_score'],
        rouge_scores['exact_match']
    ]
    bars2 = ax2.bar(quality_metrics, quality_values, color=['#9467bd', '#8c564b'])
    ax2.set_ylabel('Score')
    ax2.set_title('Quality Metrics', fontweight='bold')
    # Add value labels on bars
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=9)
    ax2.grid(axis='y', alpha=0.3)

    # 3. Performance Metrics
    ax3 = plt.subplot(2, 3, 3)
    perf_metrics = metrics
    tokens_per_sec = perf_metrics['tokens_per_second']['mean']
    time_per_token = perf_metrics['time_per_token']['mean'] * 1000  # Convert to ms

    x = np.arange(2)
    width = 0.6
    bars3_1 = ax3.bar([0], [tokens_per_sec], width, color='#17becf', label='Tokens/sec')
    ax3.set_ylabel('Tokens per Second', color='#17becf', fontweight='bold')
    ax3.tick_params(axis='y', labelcolor='#17becf')
    ax3.set_xticks([0])
    ax3.set_xticklabels(['Throughput'])
    ax3.set_title('Generation Performance', fontweight='bold')
    ax3.text(0, tokens_per_sec, f'{tokens_per_sec:.2f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax3_twin = ax3.twinx()
    bars3_2 = ax3_twin.bar([1], [time_per_token], width, color='#e377c2', label='ms/token')
    ax3_twin.set_ylabel('Time per Token (ms)', color='#e377c2', fontweight='bold')
    ax3_twin.tick_params(axis='y', labelcolor='#e377c2')
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(['Tokens/sec', 'ms/token'])
    ax3_twin.text(1, time_per_token, f'{time_per_token:.2f}',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 4. Time Statistics
    ax4 = plt.subplot(2, 3, 4)
    total_time = perf_metrics['total_time']['mean']
    ax4.barh(['Avg Total Time'], [total_time], color='#bcbd22')
    ax4.set_xlabel('Time (seconds)')
    ax4.set_title('Average Generation Time', fontweight='bold')
    ax4.text(total_time, 0, f'{total_time:.2f}s',
            ha='left', va='center', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax4.grid(axis='x', alpha=0.3)

    # 5. Configuration Summary
    ax5 = plt.subplot(2, 3, 5)
    ax5.axis('off')
    config_text = f"""Model Configuration

Model: {model_config.get('model', 'N/A')}
Strategy: {gen_config.get('generation_strategy', 'N/A')}
Max Steps: {gen_config.get('max_steps', 'N/A')}
Temperature: {gen_config.get('temperature', 'N/A')}
Top-p: {gen_config.get('top_p', 'N/A')}
Exit Layer: {gen_config.get('exit_layer', 'N/A')}
Num Speculations: {gen_config.get('num_speculations', 'N/A')}
    """
    ax5.text(0.1, 0.5, config_text, transform=ax5.transAxes,
            fontsize=10, verticalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 6. Key Metrics Summary
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    summary_text = f"""Performance Summary

Acceptance Rate: {perf_metrics['acceptance_rate']['mean']:.1%}
Tokens/Second: {tokens_per_sec:.2f}
Time/Token: {time_per_token:.2f} ms
Avg Total Time: {total_time:.2f} s

ROUGE-L: {rouge_scores['rouge-l']:.4f}
ROUGE-1: {rouge_scores['rouge-1']:.4f}
BLEU: {rouge_scores['bleu_score']:.4f}
    """
    ax6.text(0.1, 0.5, summary_text, transform=ax6.transAxes,
            fontsize=10, verticalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    # Main title
    fig.suptitle(f'LayerSkip Benchmark Results - {model_config.get("model", "Unknown Model")}',
                fontsize=16, fontweight='bold')

    plt.tight_layout()

    # Save figure
    output_path = Path(output_dir) / 'benchmark_visualization.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to: {output_path}")

    # Also save as PDF
    output_path_pdf = Path(output_dir) / 'benchmark_visualization.pdf'
    plt.savefig(output_path_pdf, bbox_inches='tight')
    print(f"PDF version saved to: {output_path_pdf}")

    plt.show()

    return fig

def print_summary(results):
    """Print a text summary of the results"""
    print("\n" + "="*60)
    print("BENCHMARK RESULTS SUMMARY")
    print("="*60)

    print("\nModel Configuration:")
    print(f"  Model: {results['model_config'].get('model')}")
    print(f"  Strategy: {results['generation_config'].get('generation_strategy')}")

    print("\nDataset:")
    print(f"  Dataset: {results['benchmark_config'].get('dataset')}")
    print(f"  Samples: {results['benchmark_config'].get('num_samples')}")

    print("\nQuality Metrics:")
    for metric, value in results['metrics']['predicted_text'].items():
        print(f"  {metric}: {value:.4f}")

    print("\nPerformance Metrics:")
    for category in ['acceptance_rate', 'total_time', 'time_per_token', 'tokens_per_second']:
        for metric, value in results['metrics'][category].items():
            print(f"  {category}.{metric}: {value:.4f}")

    print("="*60 + "\n")

if __name__ == "__main__":
    # Parse the benchmark results
    benchmark_file = "/data/vgupta345/layer_skipping_trials/LayerSkip/logs/llama3-8b-baseline/benchmark_20251016_232852.json"
    output_dir = "/data/vgupta345/layer_skipping_trials/LayerSkip/logs/llama3-8b-baseline"

    print(f"Parsing benchmark results from: {benchmark_file}")
    results = parse_benchmark_file(benchmark_file)

    # Print summary
    print_summary(results)

    # Create visualizations
    create_visualizations(results, output_dir)
