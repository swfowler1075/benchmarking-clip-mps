import csv
from pathlib import Path
import matplotlib.pyplot as plt


def generate_plots():
    results_dir = Path(__file__).resolve().parent.parent / "results"

    with open(results_dir / "benchmark_results.csv") as f:
        rows = list(csv.DictReader(f))

    labels = [f"{r['device'].upper()}\n{r['precision']}" for r in rows]
    throughput = [float(r["throughput_img_sec"]) for r in rows]
    memory = [float(r["peak_memory_mb"]) for r in rows]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, throughput, color=["gray", "gray", "steelblue", "steelblue"])
    plt.ylabel("Images / Second")
    plt.title("CLIP Inference Throughput (CPU vs. MPS)")
    plt.tight_layout()
    plt.savefig(results_dir / "throughput.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.bar(labels, memory, color=["gray", "gray", "coral", "coral"])
    plt.ylabel("GPU Memory (MB)")
    plt.title("Peak MPS Memory Usage")
    plt.tight_layout()
    plt.savefig(results_dir / "memory.png", dpi=200)
    plt.close()

    print("Saved throughput.png and memory.png")


if __name__ == "__main__":
    generate_plots()