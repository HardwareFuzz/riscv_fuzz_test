#!/usr/bin/env python3
"""
Generate coverage growth plot from coverage_history.jsonl
"""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt

def plot_coverage_growth(run_dir: Path):
    """Generate coverage growth PNG from coverage_history.jsonl"""
    history_file = run_dir / "coverage_history.jsonl"
    output_file = run_dir / "coverage_growth.png"

    if not history_file.exists():
        print(f"Error: {history_file} not found", file=sys.stderr)
        return 1

    # Parse JSONL file
    run_ids = []
    coverage_points = []

    with open(history_file, 'r') as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                run_ids.append(entry['run_id'])
                coverage_points.append(entry['seen_total'])

    if len(run_ids) < 2:
        print(f"Not enough data points: {len(run_ids)}", file=sys.stderr)
        return 0

    # Create figure with high DPI
    fig, ax = plt.subplots(figsize=(12, 7), dpi=100)

    # Plot coverage growth line
    ax.plot(run_ids, coverage_points,
            color='#2E86AB', linewidth=2,
            marker='o', markersize=3, markevery=max(1, len(run_ids)//50))

    # Styling
    ax.set_xlabel('Run ID', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cumulative Coverage Points', fontsize=12, fontweight='bold')
    ax.set_title('Coverage Growth Over Time', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_facecolor('#F8F9FA')
    fig.patch.set_facecolor('white')

    # Add statistics text box
    max_cov = max(coverage_points)
    final_cov = coverage_points[-1]
    total_runs = len(run_ids)

    stats_text = f'Total Runs: {total_runs}\nMax Coverage: {max_cov}\nFinal Coverage: {final_cov}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Tight layout and save
    plt.tight_layout()
    plt.savefig(output_file, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Coverage plot saved to: {output_file}")
    return 0

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <run_directory>", file=sys.stderr)
        sys.exit(1)

    run_dir = Path(sys.argv[1])
    if not run_dir.is_dir():
        print(f"Error: {run_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    sys.exit(plot_coverage_growth(run_dir))
