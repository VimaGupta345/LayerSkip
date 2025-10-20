#!/usr/bin/env python3
"""
Compare LayerSkip benchmark results across different exit layers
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

def load_all_results():
    """Load all benchmark results from the logs folder"""
    log_dir = Path("/data/vgupta345/layer_skipping_trials/LayerSkip/logs")

    benchmark_files = [
        ("Baseline (32 layers)", log_dir / "llama3-8b-baseline" / "benchmark_20251016_232852.json", -1),
        ("Exit Layer 8", log_dir / "llama3-8b-exit8" / "benchmark_20251016_235005.json", 8),
        ("Exit Layer 16", log_dir / "llama3-8b-exit16" / "benchmark_20251016_235627.json", 16),
        ("Exit Layer 24", log_dir / "llama3-8b-exit24" / "benchmark_20251017_000725.json", 24),
    ]

    results = []
    for name, filepath, exit_layer in benchmark_files:
        if filepath.exists():
            data = parse_benchmark_file(filepath)
            data['name'] = name
            data['exit_layer'] = exit_layer
            results.append(data)
            print(f"Loaded: {name} (exit_layer={exit_layer})")
        else:
            print(f"Warning: {filepath} not found")

    return results

def create_comparison_plot(results):
    """Create comparison plots across different exit layers"""

    # Extract data
    exit_layers = [r['exit_layer'] for r in results]
    names = [r['name'] for r in results]

    # Accuracy metrics
    rouge_l = [r['metrics']['predicted_text']['rouge-l'] for r in results]
    rouge_1 = [r['metrics']['predicted_text']['rouge-1'] for r in results]
    rouge_2 = [r['metrics']['predicted_text']['rouge-2'] for r in results]
    rouge_3 = [r['metrics']['predicted_text']['rouge-3'] for r in results]
    bleu = [r['metrics']['predicted_text']['bleu_score'] for r in results]
    edit_distance = [r['metrics']['predicted_text']['exact_match'] for r in results]

    # Performance metrics
    tokens_per_sec = [r['metrics']['tokens_per_second']['mean'] for r in results]
    time_per_token = [r['metrics']['time_per_token']['mean'] * 1000 for r in results]  # Convert to ms
    total_time = [r['metrics']['total_time']['mean'] for r in results]

    # Create figure with subplots
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    fig.suptitle('LayerSkip: Accuracy vs Exit Layer Comparison', fontsize=16, fontweight='bold', y=0.995)

    # Colors for consistency
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    # Plot 1: ROUGE-L
    ax1 = axes[0, 0]
    ax1.plot(exit_layers, rouge_l, marker='o', linewidth=2, markersize=8, color=colors[0])
    ax1.set_xlabel('Exit Layer', fontweight='bold')
    ax1.set_ylabel('ROUGE-L Score', fontweight='bold')
    ax1.set_title('ROUGE-L vs Exit Layer', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(exit_layers)
    ax1.set_xticklabels(['Baseline\n(32)', '8', '16', '24'])
    for i, (x, y) in enumerate(zip(exit_layers, rouge_l)):
        ax1.annotate(f'{y:.4f}', (x, y), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=9, fontweight='bold')

    # Plot 2: ROUGE-1
    ax2 = axes[0, 1]
    ax2.plot(exit_layers, rouge_1, marker='o', linewidth=2, markersize=8, color=colors[1])
    ax2.set_xlabel('Exit Layer', fontweight='bold')
    ax2.set_ylabel('ROUGE-1 Score', fontweight='bold')
    ax2.set_title('ROUGE-1 vs Exit Layer', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(exit_layers)
    ax2.set_xticklabels(['Baseline\n(32)', '8', '16', '24'])
    for i, (x, y) in enumerate(zip(exit_layers, rouge_1)):
        ax2.annotate(f'{y:.4f}', (x, y), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=9, fontweight='bold')

    # Plot 3: ROUGE-2
    ax3 = axes[0, 2]
    ax3.plot(exit_layers, rouge_2, marker='o', linewidth=2, markersize=8, color=colors[2])
    ax3.set_xlabel('Exit Layer', fontweight='bold')
    ax3.set_ylabel('ROUGE-2 Score', fontweight='bold')
    ax3.set_title('ROUGE-2 vs Exit Layer', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(exit_layers)
    ax3.set_xticklabels(['Baseline\n(32)', '8', '16', '24'])
    for i, (x, y) in enumerate(zip(exit_layers, rouge_2)):
        ax3.annotate(f'{y:.4f}', (x, y), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=9, fontweight='bold')

    # Plot 4: ROUGE-3
    ax4 = axes[1, 0]
    ax4.plot(exit_layers, rouge_3, marker='o', linewidth=2, markersize=8, color=colors[3])
    ax4.set_xlabel('Exit Layer', fontweight='bold')
    ax4.set_ylabel('ROUGE-3 Score', fontweight='bold')
    ax4.set_title('ROUGE-3 vs Exit Layer', fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(exit_layers)
    ax4.set_xticklabels(['Baseline\n(32)', '8', '16', '24'])
    for i, (x, y) in enumerate(zip(exit_layers, rouge_3)):
        ax4.annotate(f'{y:.4f}', (x, y), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=9, fontweight='bold')

    # Plot 5: Edit Distance
    ax5 = axes[1, 1]
    ax5.plot(exit_layers, edit_distance, marker='o', linewidth=2, markersize=8, color='#9467bd')
    ax5.set_xlabel('Exit Layer', fontweight='bold')
    ax5.set_ylabel('Edit Distance', fontweight='bold')
    ax5.set_title('Edit Distance vs Exit Layer', fontweight='bold')
    ax5.grid(True, alpha=0.3)
    ax5.set_xticks(exit_layers)
    ax5.set_xticklabels(['Baseline\n(32)', '8', '16', '24'])
    for i, (x, y) in enumerate(zip(exit_layers, edit_distance)):
        ax5.annotate(f'{y:.1f}', (x, y), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=9, fontweight='bold')

    # Plot 6: Tokens per Second (Performance)
    ax6 = axes[1, 2]
    ax6.plot(exit_layers, tokens_per_sec, marker='s', linewidth=2, markersize=8, color='#17becf')
    ax6.set_xlabel('Exit Layer', fontweight='bold')
    ax6.set_ylabel('Tokens/Second', fontweight='bold')
    ax6.set_title('Generation Speed vs Exit Layer', fontweight='bold')
    ax6.grid(True, alpha=0.3)
    ax6.set_xticks(exit_layers)
    ax6.set_xticklabels(['Baseline\n(32)', '8', '16', '24'])
    for i, (x, y) in enumerate(zip(exit_layers, tokens_per_sec)):
        ax6.annotate(f'{y:.1f}', (x, y), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=9, fontweight='bold')

    # Plot 7: Time per Token
    ax7 = axes[2, 0]
    ax7.plot(exit_layers, time_per_token, marker='s', linewidth=2, markersize=8, color='#e377c2')
    ax7.set_xlabel('Exit Layer', fontweight='bold')
    ax7.set_ylabel('Time per Token (ms)', fontweight='bold')
    ax7.set_title('Latency vs Exit Layer', fontweight='bold')
    ax7.grid(True, alpha=0.3)
    ax7.set_xticks(exit_layers)
    ax7.set_xticklabels(['Baseline\n(32)', '8', '16', '24'])
    for i, (x, y) in enumerate(zip(exit_layers, time_per_token)):
        ax7.annotate(f'{y:.2f}', (x, y), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=9, fontweight='bold')

    # Plot 8: Total Time
    ax8 = axes[2, 1]
    ax8.plot(exit_layers, total_time, marker='s', linewidth=2, markersize=8, color='#bcbd22')
    ax8.set_xlabel('Exit Layer', fontweight='bold')
    ax8.set_ylabel('Avg Total Time (s)', fontweight='bold')
    ax8.set_title('Average Generation Time vs Exit Layer', fontweight='bold')
    ax8.grid(True, alpha=0.3)
    ax8.set_xticks(exit_layers)
    ax8.set_xticklabels(['Baseline\n(32)', '8', '16', '24'])
    for i, (x, y) in enumerate(zip(exit_layers, total_time)):
        ax8.annotate(f'{y:.2f}', (x, y), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=9, fontweight='bold')

    # Plot 9: Summary table
    ax9 = axes[2, 2]
    ax9.axis('off')

    # Create summary data
    summary_data = []
    summary_data.append(['Exit Layer', 'ROUGE-L', 'ROUGE-1', 'Tokens/s', 'Speedup'])
    baseline_speed = tokens_per_sec[0]
    for i, (el, rl, r1, tps) in enumerate(zip(exit_layers, rouge_l, rouge_1, tokens_per_sec)):
        speedup = tps / baseline_speed
        layer_name = 'Baseline' if el == -1 else str(el)
        summary_data.append([layer_name, f'{rl:.4f}', f'{r1:.4f}', f'{tps:.1f}', f'{speedup:.2f}x'])

    table = ax9.table(cellText=summary_data, cellLoc='center', loc='center',
                     colWidths=[0.15, 0.18, 0.18, 0.18, 0.18])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 2)

    # Style header row
    for i in range(5):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Alternate row colors
    for i in range(1, len(summary_data)):
        for j in range(5):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#E7E6E6')

    ax9.set_title('Performance Summary', fontweight='bold', pad=20)

    plt.tight_layout()

    # Save figure
    output_path = Path("/data/vgupta345/layer_skipping_trials/LayerSkip/logs/exit_layer_comparison.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nComparison plot saved to: {output_path}")

    # Also save as PDF
    output_path_pdf = Path("/data/vgupta345/layer_skipping_trials/LayerSkip/logs/exit_layer_comparison.pdf")
    plt.savefig(output_path_pdf, bbox_inches='tight')
    print(f"PDF version saved to: {output_path_pdf}")

    return fig

def print_comparison_summary(results):
    """Print a comparison summary"""
    print("\n" + "="*80)
    print("EXIT LAYER COMPARISON SUMMARY")
    print("="*80)

    baseline = results[0]

    for result in results:
        exit_layer = result['exit_layer']
        metrics = result['metrics']

        print(f"\n{result['name']} (exit_layer={exit_layer}):")
        print(f"  ROUGE-L:  {metrics['predicted_text']['rouge-l']:.4f}")
        print(f"  ROUGE-1:  {metrics['predicted_text']['rouge-1']:.4f}")
        print(f"  ROUGE-2:  {metrics['predicted_text']['rouge-2']:.4f}")
        print(f"  ROUGE-3:  {metrics['predicted_text']['rouge-3']:.4f}")
        print(f"  Edit Dist: {metrics['predicted_text']['exact_match']:.1f}")
        print(f"  Tokens/s:  {metrics['tokens_per_second']['mean']:.2f}")

        if exit_layer != -1:
            speedup = metrics['tokens_per_second']['mean'] / baseline['metrics']['tokens_per_second']['mean']
            rouge_l_ratio = metrics['predicted_text']['rouge-l'] / baseline['metrics']['predicted_text']['rouge-l']
            print(f"  Speedup:   {speedup:.2f}x")
            print(f"  ROUGE-L %: {rouge_l_ratio*100:.1f}% of baseline")

    print("="*80 + "\n")

if __name__ == "__main__":
    # Load all results
    results = load_all_results()

    if len(results) == 0:
        print("No benchmark results found!")
        exit(1)

    # Print comparison summary
    print_comparison_summary(results)

    # Create comparison plot
    create_comparison_plot(results)
