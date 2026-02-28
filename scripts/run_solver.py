"""Run a single solver on a given instance.

Usage:
    python scripts/run_solver.py --solver SA --instance generated --num-farms 50 --time 60
    python scripts/run_solver.py --solver GA --instance solomon --solomon-file data/solomon/C101.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roteirizador.instances import GeneratorConfig, generate_instance, parse_solomon
from roteirizador.solvers import ALNS, GeneticAlgorithm, SimulatedAnnealing, SolverConfig
from roteirizador.visualization import render_routes_map


SOLVER_MAP = {
    "SA": SimulatedAnnealing,
    "GA": GeneticAlgorithm,
    "ALNS": ALNS,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single VRPTW solver")
    parser.add_argument("--solver", choices=["SA", "GA", "ALNS"], required=True)
    parser.add_argument("--instance", choices=["generated", "solomon"], default="generated")
    parser.add_argument("--solomon-file", type=str, default=None, help="Path to Solomon .txt file")
    parser.add_argument("--num-farms", type=int, default=50)
    parser.add_argument("--region", type=str, default="mato_grosso")
    parser.add_argument("--time", type=float, default=60.0, help="Max time in seconds")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument("--visualize", action="store_true", help="Generate a route map after solving")
    parser.add_argument("--output-map", type=str, default=None, help="Path for the map file (default: output/maps/<inst>_<solver>.html)")
    args = parser.parse_args()

    # Build instance
    if args.instance == "solomon":
        if not args.solomon_file:
            print("Error: --solomon-file is required for solomon instances")
            sys.exit(1)
        instance = parse_solomon(Path(args.solomon_file))
        inst_name = Path(args.solomon_file).stem
    else:
        config = GeneratorConfig(
            num_farms=args.num_farms,
            region=args.region,
            seed=args.seed,
        )
        instance = generate_instance(config)
        inst_name = f"generated_{args.num_farms}_{args.region}"

    # Build solver config
    solver_config = SolverConfig(
        max_iterations=args.iterations,
        max_time_seconds=args.time,
        seed=args.seed,
    )

    # Run solver
    solver_cls = SOLVER_MAP[args.solver]
    solver = solver_cls(instance, solver_config)
    print(f"Running {args.solver} on {inst_name} (seed={args.seed}, time={args.time}s)...")
    result = solver.solve()

    # Print results
    sol = result.best_solution
    status = "FEASIBLE" if sol.is_feasible else "INFEASIBLE"
    print(f"\nResult: {status}")
    print(f"  Objective: {sol.objective_value:.2f}")
    print(f"  Distance:  {sol.total_distance:.2f}")
    print(f"  Vehicles:  {sol.num_vehicles_used}")
    print(f"  Unserved:  {len(sol.unserved_farms())}")
    print(f"  Time:      {result.total_time:.2f}s")
    print(f"  Iterations: {result.iterations}")

    # Save output
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "solver": args.solver,
            "instance": inst_name,
            "seed": args.seed,
            "objective": sol.objective_value,
            "is_feasible": sol.is_feasible,
            "num_vehicles": sol.num_vehicles_used,
            "total_distance": sol.total_distance,
            "total_time": result.total_time,
            "iterations": result.iterations,
            "convergence_log": result.convergence_log,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"\nResults saved to {output_path}")

    # Render route map
    if args.visualize:
        import webbrowser
        map_path = args.output_map or f"output/maps/{inst_name}_{args.solver}.html"
        out = render_routes_map(sol, map_path)
        print(f"Map saved to {out}")
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
