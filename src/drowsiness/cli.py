"""Command line entry point: `drowsiness <command>`."""

from __future__ import annotations

import argparse
import logging
import sys

from drowsiness.config import RESULTS, load_config
from drowsiness.evaluation.splits import PROTOCOLS
from drowsiness.models.registry import CARDS


def build_parser() -> argparse.ArgumentParser:
    ids = [c.id for c in CARDS]
    parser = argparse.ArgumentParser(prog="drowsiness", description=__doc__)
    parser.add_argument("--config", help="YAML file (default: configs/default.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="fetch and verify the public dataset")
    sub.add_parser("legacy", help="reproduce the V1 result and test its validity")
    run = sub.add_parser("run", help="run evaluation experiments")
    run.add_argument("--protocol", nargs="+", default=["loso"], choices=list(PROTOCOLS))
    run.add_argument("--resume", action="store_true", help="skip results that are already saved")
    sub.add_parser("ablation", help="compare preprocessing and feature choices under LOSO")
    sub.add_parser("compare", help="paired significance tests across subjects")
    final = sub.add_parser("train-final", help="fit models on all subjects")
    explain = sub.add_parser("explain", help="compute explanations on held-out subjects")
    for command in (run, final, explain):
        command.add_argument("--models", nargs="+", default=ids, choices=ids)
    sub.add_parser("verify", help="recompute saved metrics from saved predictions")
    serve = sub.add_parser("serve", help="start the API (and the built frontend)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Imports are local so that, for example, `verify` does not need the raw dataset.
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("drowsiness.api.main:app", host=args.host, port=args.port)
        return 0
    if args.command == "download":
        from drowsiness.data.download import download

        download(config)
        return 0
    if args.command == "verify":
        from drowsiness.evaluation.runner import verify_results

        problems = verify_results()
        print("\n".join(problems) or "All saved metrics match their saved predictions.")
        return 1 if problems else 0
    if args.command == "compare":
        from drowsiness.evaluation.compare import compare_models

        compare_models(config)
        return 0

    from drowsiness.data.dataset import load_dataset

    ds = load_dataset(config)
    if args.command == "legacy":
        from drowsiness.evaluation.legacy import run_legacy

        run_legacy(ds, config)
    elif args.command == "run":
        from drowsiness.evaluation.runner import run_experiment

        for protocol in args.protocol:
            for model in args.models:
                if args.resume and (RESULTS / protocol / model / "result.json").exists():
                    continue
                m = run_experiment(protocol, model, ds, config)["metrics"]
                print(
                    f"{protocol:18s} {model:20s} acc={m['accuracy']:.4f} "
                    f"f1={m['macro_f1']:.4f} auc={m['roc_auc']:.4f}",
                    flush=True,
                )
    elif args.command == "train-final":
        from drowsiness.evaluation.runner import train_final

        for model in args.models:
            train_final(model, ds, config)
    elif args.command == "ablation":
        from drowsiness.evaluation.ablation import run_ablation

        run_ablation(ds, config)
    elif args.command == "explain":
        from drowsiness.explain import explain_models

        explain_models(args.models, ds, config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
