
import logging
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)

import os
import csv
from pathlib import Path
import statistics
import yaml

import mlflow #https://mlflow.org/docs/latest/ml/


from awa2_dataset_loader import AwA2DatasetLoader

#Suppress Hub INFO/WARNING logs globally
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"

from cliploader import CLIPLoader

"""
DEV NOTES — main.py
Role: Benchmark Orchestrator & MLflow Experiment Logger
---------------------------------------------------------------------------
- Reads hyperparameters, device targets, and prompt templates from config/config.yaml.
- Pulls unseen class splits and image paths via AwA2DatasetLoader.
- Executes 1 warm-up pass on MPS (excluded from metrics), then runs 10 timed trials
  comparing CPU (Float32) vs. MPS (Float16/Float32).
- Captures and logs to local MLflow (`mlruns/`):
  1. Average batch latency (ms) across 10 trials
  2. Throughput (images/sec)
  3. Peak MPS memory allocation (MB)
  4. Top-1 zero-shot classification accuracy parity between CPU and MPS
  
-
"""

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DB_PATH = PROJECT_ROOT / "results//mlflow.db"
mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")
mlflow.set_registry_uri(f"sqlite:///{DB_PATH}")
mlflow.set_experiment("CLIP-AwA2-MPS-Benchmark")


def build_eval_samples(
    loader: AwA2DatasetLoader,
    unseen_classes: list[str],
    limit_per_class: int | None = None,
) -> tuple[list[str], list[int]]:
    raw_paths = loader.get_image_paths(unseen_classes)
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(unseen_classes)}
    counts = {cls_name: 0 for cls_name in unseen_classes}

    image_paths, labels = [], []
    for p in raw_paths:
        cls_name = Path(p).parent.name
        if cls_name not in class_to_idx:
            continue
        if limit_per_class and counts[cls_name] >= limit_per_class:
            continue
        image_paths.append(str(p))
        labels.append(class_to_idx[cls_name])
        counts[cls_name] += 1

    return image_paths, labels


def run_benchmark(
    model_name: str,
    device: str,
    precision: str,
    unseen_classes: list[str],
    image_paths: list[str],
    labels: list[int],
    batch_size: int = 32,
    num_trials: int = 10,
    template: str = "a photo of a {}",
) -> dict:
    runner = CLIPLoader(model_name=model_name, device=device, precision=precision)
    text_stats = runner.encode_classes(unseen_classes, template=template)

    batches = [
        (image_paths[i : i + batch_size], labels[i : i + batch_size])
        for i in range(0, len(image_paths), batch_size)
    ]

    # 1 warm-up pass (excluded from timing)
    for batch_paths, _ in batches:
        runner.predict_batch(batch_paths)

    trial_latencies_ms = []
    peak_memory_mb = text_stats["memory_mb"]
    accuracy = 0.0

    for trial in range(num_trials):
        total_ms = 0.0
        correct = 0

        for batch_paths, batch_labels in batches:
            preds, _, inf_ms = runner.predict_batch(batch_paths)
            total_ms += inf_ms
            peak_memory_mb = max(peak_memory_mb, runner.get_allocated_memory_mb())

            if trial == 0:
                target = preds.new_tensor(batch_labels)
                correct += (preds == target).sum().item()

        trial_latencies_ms.append(total_ms)
        if trial == 0:
            accuracy = correct / len(labels)

    mean_total_ms = statistics.mean(trial_latencies_ms)
    std_total_ms = statistics.stdev(trial_latencies_ms) if num_trials > 1 else 0.0
    mean_batch_ms = mean_total_ms / len(batches)
    throughput = len(image_paths) / (mean_total_ms / 1000.0)

    result = {
        "model_name": model_name,
        "device": device,
        "precision": precision,
        "batch_size": batch_size,
        "num_trials": num_trials,
        "num_images": len(image_paths),
        "template": template,
        "text_encode_ms": round(text_stats["text_encode_ms"], 3),
        "mean_total_ms": round(mean_total_ms, 3),
        "std_total_ms": round(std_total_ms, 3),
        "mean_batch_ms": round(mean_batch_ms, 3),
        "throughput_img_sec": round(throughput, 2),
        "peak_memory_mb": round(peak_memory_mb, 2),
        "top1_accuracy": round(accuracy, 4),
    }

    print(
        f"[{device.upper()} | {precision}] "
        f"Batch: {result['mean_batch_ms']:.2f} ms | "
        f"Throughput: {result['throughput_img_sec']:.1f} img/s | "
        f"Mem: {result['peak_memory_mb']:.1f} MB | "
        f"Acc: {result['top1_accuracy']:.4f}"
    )
    return result


def save_results_csv(results: list[dict], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved benchmark results to {output_path}")


def load_config(configfile: str) -> dict:
    config_file = PROJECT_ROOT / configfile
    with open(config_file, "r") as file:
        return yaml.safe_load(file)


def main():
    configfile = load_config("config/config.yaml")

    loader = AwA2DatasetLoader(configfile)
    _, _, unseen_cls = loader.load_splits()

    print("Indexing unseen test dataset images...")
    image_paths, labels = build_eval_samples(
        loader,
        unseen_cls,
        limit_per_class=configfile.get("benchmark", {}).get("limit_per_class"),
    )
    print(f"Loaded {len(image_paths)} images across {len(unseen_cls)} unseen classes.")

    configs = [
        ("cpu", "float32"),
        ("cpu", "float16"),
        ("mps", "float32"),
        ("mps", "float16")

    ]

    results = []
    model_name = configfile.get("model", {}).get("name", "openai/clip-vit-base-patch32")
    batch_size = configfile.get("benchmark", {}).get("batch_size", 32)
    num_trials = configfile.get("benchmark", {}).get("num_trials", 10)
    template = configfile.get("prompt", {}).get("template", "a photo of a {}")

    for device, precision in configs:
        res = run_benchmark(
            model_name=model_name,
            device=device,
            precision=precision,
            unseen_classes=unseen_cls,
            image_paths=image_paths,
            labels=labels,
            batch_size=batch_size,
            num_trials=num_trials,
            template=template,
        )
        results.append(res)

        # with mlflow.start_run(run_name=f"{device}_{precision}_bs{batch_size}"):
        #     mlflow.log_params({
        #         "model_name": model_name,
        #         "device": device,
        #         "precision": precision,
        #         "batch_size": batch_size,
        #         "num_trials": num_trials,
        #         "num_images": len(image_paths),
        #         "template": template,
        #     })
        #     mlflow.log_metrics({
        #         "text_encode_ms": res["text_encode_ms"],
        #         "mean_total_ms": res["mean_total_ms"],
        #         "std_total_ms": res["std_total_ms"],
        #         "mean_batch_ms": res["mean_batch_ms"],
        #         "throughput_img_sec": res["throughput_img_sec"],
        #         "peak_memory_mb": res["peak_memory_mb"],
        #         "top1_accuracy": res["top1_accuracy"],
        #     })

    if results:
        save_results_csv(results, PROJECT_ROOT / "results" / "benchmark_results.csv")


if __name__ == "__main__":
    main()