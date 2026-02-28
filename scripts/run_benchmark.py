"""Run benchmark: 3 solvers × N instances × 5 seeds.

Usage:
    python scripts/run_benchmark.py --time 30 --iterations 5000
    python scripts/run_benchmark.py --farm-sizes 25 50 100 --seeds 1 2 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roteirizador.benchmark.metrics import compute_metrics
from roteirizador.benchmark.runner import run_benchmark
from roteirizador.instances import GeneratorConfig, generate_instance, parse_solomon
from roteirizador.models import Instance
from roteirizador.solvers import SolverConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run benchmark across solvers and instances")
    parser.add_argument("--time", type=float, default=30.0, help="Max time per solver run (seconds)")
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--solvers", nargs="+", default=["SA", "GA", "ALNS"])
    parser.add_argument("--farm-sizes", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--region", type=str, default="mato_grosso")
    parser.add_argument("--solomon-dir", type=str, default=None, help="Directory with Solomon .txt files")
    parser.add_argument("--output", type=str, default="output/results/benchmark.json")
    args = parser.parse_args()

    instances: dict[str, Instance] = {}

    # Solomon instances
    if args.solomon_dir:
        solomon_path = Path(args.solomon_dir)
        for txt_file in sorted(solomon_path.glob("*.txt")):
            try:
                inst = parse_solomon(txt_file)
                instances[txt_file.stem] = inst
                print(f"Loaded Solomon instance: {txt_file.stem} ({inst.num_farms} farms)")
            except Exception as e:
                print(f"Failed to parse {txt_file}: {e}")

    # Generated instances
    for size in args.farm_sizes:
        cfg = GeneratorConfig(num_farms=size, region=args.region, seed=42)
        inst = generate_instance(cfg)
        name = f"gen_{args.region}_{size}"
        instances[name] = inst
        print(f"Generated instance: {name} ({inst.num_farms} farms)")

    if not instances:
        print("No instances to benchmark!")
        sys.exit(1)

    # Run benchmark
    solver_config = SolverConfig(
        max_iterations=args.iterations,
        max_time_seconds=args.time,
    )

    print(f"\nBenchmark: {args.solvers} × {len(instances)} instances × {len(args.seeds)} seeds")
    print(f"Config: max_iter={args.iterations}, max_time={args.time}s\n")

    result = run_benchmark(
        instances=instances,
        solver_names=args.solvers,
        seeds=args.seeds,
        solver_config=solver_config,
        verbose=True,
    )

    # Save results
    output_path = Path(args.output)
    result.save(output_path)
    print(f"\nResults saved to {output_path}")

    # Print comparative metrics
    print("\n" + "=" * 80)
    print("COMPARATIVE METRICS")
    print("=" * 80 + "\n")
    report = compute_metrics(result)
    report.print_summary()


if __name__ == "__main__":
    main()
