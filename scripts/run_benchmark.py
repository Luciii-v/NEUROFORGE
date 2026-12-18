"""Reproducible end-to-end benchmark: search -> train winner -> train baselines.

Every model uses the same split, seed and final-training protocol
(validation-selected checkpoint, test evaluated once). Results are printed as a
table and saved to runs/<run_id>/benchmark.json.

    python scripts/run_benchmark.py "datasets/crop pest dataset" \
        --search-space hybrid --generations 5 --population 8 --proxy-epochs 3 --epochs 40 \
        --baselines manual_cnn efficientnet_b0 resnet18 mobilenet_v3 shufflenet_v2
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import architect  # noqa: E402
import neuroforge_core  # noqa: E402

TRANSFER = {"efficientnet_b0", "resnet18", "mobilenet_v3", "shufflenet_v2"}


def load_finished_search(run_id, dataset_dir):
    """Rebuild run_architect_search's return value from a finished search's saved files."""
    run_dir = ROOT / "runs" / run_id
    summary_path, history_path = run_dir / "search_summary.json", run_dir / "search_history.json"
    if not summary_path.exists() or not history_path.exists():
        raise SystemExit(f"{run_dir} has no finished search (search_summary.json and search_history.json)")
    summary = json.loads(summary_path.read_text())
    history = json.loads(history_path.read_text())
    saved_root = (summary.get("dataset") or {}).get("dataset_root")
    if saved_root and Path(saved_root).resolve() != Path(dataset_dir).resolve():
        raise SystemExit(f"search {run_id} ran on {saved_root}, not {dataset_dir}")
    best = next((item for item in history if item.get("candidate_id") == summary["best_candidate_id"]), None)
    print(f"Resuming search {run_id}: skipping the search, training its winner {summary['best_candidate_id']}")
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "best_candidate_id": summary["best_candidate_id"],
        "best_config": summary["best_config"],
        "best_result": best,
        "manual_baseline": summary.get("manual_baseline"),
        "history": history,
        "metadata": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--proxy-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--baseline-epochs", type=int, default=None, help="defaults to --epochs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baselines", nargs="*", default=["manual_cnn", "efficientnet_b0", "resnet18"])
    parser.add_argument("--no-promote", action="store_true",
                        help="leave the studio's active model and baseline files untouched; everything stays in runs/<run_id>/")
    parser.add_argument("--search-space", choices=architect.SEARCH_SPACES, default="hybrid",
                        help="hybrid: scratch CNNs and pretrained backbones compete; scratch: original from-scratch search")
    parser.add_argument("--large-backbones", action="store_true", help="also search ResNet-50, ConvNeXt-Tiny, EfficientNet-V2-S (downloads weights once)")
    parser.add_argument("--promote-top-k", type=int, default=2, help="re-train this many finalists for longer before choosing (0 = off)")
    parser.add_argument("--target-accuracy", type=float, default=None,
                        help="stop the search once a design reaches this validation accuracy (%%); --generations becomes the cap")
    parser.add_argument("--time-budget", type=float, default=None, help="stop the search after this many minutes (checked between generations)")
    parser.add_argument("--resume-search", metavar="RUN_ID", default=None,
                        help="skip the search and train the winner a finished search saved in runs/RUN_ID "
                             "(for when the final training was interrupted); search options are ignored")
    args = parser.parse_args()

    dataset_dir = str(neuroforge_core.find_imagefolder_dataset_root(Path(args.dataset).expanduser().resolve()))
    meta = neuroforge_core.get_dataset_metadata(dataset_dir)
    print(f"Dataset: {meta['dataset_root']} · {meta['num_classes']} classes · splits {meta.get('splits')}")

    started = time.time()
    if args.resume_search:
        search = load_finished_search(args.resume_search, dataset_dir)
    else:
        search = architect.run_architect_search(
            generations=args.generations,
            population_size=args.population,
            proxy_epochs=args.proxy_epochs,
            dataset_dir=dataset_dir,
            seed=args.seed,
            output_dir=str(ROOT),
            search_space=args.search_space,
            large_backbones=args.large_backbones,
            promote_top_k=args.promote_top_k,
            target_accuracy=args.target_accuracy,
            time_budget_minutes=args.time_budget,
        )
    meta_search = search["metadata"]
    print(f"\nSearch {search['run_id']}: winner {search['best_candidate_id']} {json.dumps(search['best_config'])}")
    print(f"Stopped: {meta_search['stop_reason']} after {meta_search['generations_completed']} of {meta_search.get('generations', args.generations)} generations"
          + (f" (target {args.target_accuracy}% validation {'reached' if meta_search['target_reached'] else 'not reached'})" if args.target_accuracy else ""))

    scratch = Path(search["run_dir"])
    winner_paths = (
        (ROOT / "best_model_weights.pth", ROOT / "best_model_metadata.json", ROOT / "best_model_config.json")
        if not args.no_promote
        else (scratch / "_winner.pth", scratch / "_winner.json", scratch / "_winner_config.json")
    )
    results = {}
    results["neuroforge_winner"] = architect.train_final_model(
        config=search["best_config"],
        dataset_dir=dataset_dir,
        epochs=args.epochs,
        seed=args.seed,
        output_weights_path=str(winner_paths[0]),
        output_metadata_path=str(winner_paths[1]),
        output_config_path=str(winner_paths[2]),
        search_summary=search["metadata"],
        search_history=search["history"],
    )

    baseline_dir = scratch if args.no_promote else ROOT
    for key in args.baselines:
        transfer = key in TRANSFER
        out = architect.train_final_model(
            config=architect.MANUAL_BASELINE_CONFIG,
            dataset_dir=dataset_dir,
            epochs=args.baseline_epochs or args.epochs,
            seed=args.seed,
            output_weights_path=str(baseline_dir / f"{key}_comparison_weights.pth"),
            output_metadata_path=str(baseline_dir / f"{key}_comparison_metadata.json"),
            use_transfer_learning=transfer,
            transfer_model=key if transfer else "resnet18",
        )
        metadata_path = baseline_dir / f"{key}_comparison_metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata.update({"model_type": f"{key}_baseline", "comparison_role": f"fixed_{key}_baseline"})
        metadata_path.write_text(json.dumps(metadata, indent=2))
        results[key] = out

    for out in results.values():
        bundle_meta = json.loads((Path(out["bundle_dir"]) / "metrics.json").read_text())
        out["parameters"] = bundle_meta.get("parameters")
        out["pretrained"] = bundle_meta.get("family") in {"pretrained", "transfer_baseline"}
    print(f"\n{'model':<20}{'params':>11}{'start':>11}{'valid acc':>10}{'valid F1':>10}{'test acc':>10}{'test F1':>10}{'best ep':>9}")
    for name, out in results.items():
        v, t = out["validation_metrics"], out["held_out_test_metrics"]
        start = "ImageNet" if out["pretrained"] else "scratch"
        print(f"{name:<20}{out['parameters']:>11,}{start:>11}{v['accuracy']:>10.1f}{v['f1']:>10.1f}{t['accuracy']:>10.1f}{t['f1']:>10.1f}{out['best_epoch']:>9}")
    print(f"\ntest n={results['neuroforge_winner']['held_out_test_metrics']['sample_count']} · seed {args.seed} · {time.time() - started:.0f}s total")

    (scratch / "benchmark.json").write_text(json.dumps({"args": vars(args), "search_run": search["run_id"], "results": results}, indent=2, default=str))


if __name__ == "__main__":
    main()
