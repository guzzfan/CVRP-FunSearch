"""Run all final experiments: Baselines, LLM Search, and generate plots."""
import argparse
import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parser import load_instance
from src.solver import construct_routes, verify_solution
from src.baseline import solve_clarke_wright
from src.evaluator import evaluate_on_suite
from src.evolution import run_evolution


def nearest_neighbor_priority(current_idx, customer_idx, coords, demands, remaining_capacity, visited_mask):
    if remaining_capacity < demands[customer_idx]:
        return -1e9
    return -np.linalg.norm(coords[customer_idx] - coords[current_idx])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", type=str, default="data/A-n32-k5.vrp")
    parser.add_argument("--calls", type=int, default=50, help="Number of LLM calls to make")
    args = parser.parse_args()

    inst = load_instance(args.instance)
    print("=" * 50)
    print(f"Running Final Experiments on: {inst.name} (n={inst.n_customers})")
    print("=" * 50)

    results = {}

    # 1. Baseline: Nearest-Neighbor
    print("\n[1] Running Nearest-Neighbor Baseline...")
    t0 = time.perf_counter()
    nn_routes, nn_dist = construct_routes(inst, nearest_neighbor_priority)
    nn_time = time.perf_counter() - t0
    ok, _ = verify_solution(inst, nn_routes)
    results["Nearest-Neighbor"] = {"dist": nn_dist, "ast": "N/A", "time": nn_time}
    print(f"    -> Distance: {nn_dist:.2f}, Time: {nn_time:.4f}s, Feasible: {ok}")

    # 2. Baseline: Clarke-Wright
    print("\n[2] Running Clarke-Wright Baseline...")
    t0 = time.perf_counter()
    cw_routes, cw_dist = solve_clarke_wright(inst)
    cw_time = time.perf_counter() - t0
    results["Clarke-Wright"] = {"dist": cw_dist, "ast": "N/A", "time": cw_time}
    print(f"    -> Distance: {cw_dist:.2f}, Time: {cw_time:.4f}s")

    # 3. LLM Search
    print(f"\n[3] Running FunSearch (LLM) for {args.calls} calls...")
    print("    (This may take a while depending on API latency)")

    # 我们临时修改 evolution 里的逻辑，让它能记录历史
    # 这里为了不改动你原本的 evolution.py，我们在外部模拟一下记录
    # 实际上跑完 run_evolution 就能拿到 best_program
    best_program = run_evolution(
        instances=[inst],
        n_islands=3,
        max_calls=args.calls,
    )

    if best_program:
        results["Best LLM Heuristic"] = {
            "dist": best_program.metrics["mean_distance"],
            "ast": best_program.metrics["mean_ast"],
            "time": best_program.metrics["mean_runtime"]
        }
        print(f"    -> Best Distance: {results['Best LLM Heuristic']['dist']:.2f}")
    else:
        print("    -> LLM Search failed to find a valid program.")
        results["Best LLM Heuristic"] = {"dist": "N/A", "ast": "N/A", "time": "N/A"}

    # 4. 打印 LaTeX 表格代码
    print("\n" + "=" * 50)
    print("Copy this into your LaTeX Report:")
    print("=" * 50)
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Performance comparison on CVRPLIB " + inst.name + r"}")
    print(r"\label{tab:results}")
    print(r"\begin{tabular}{@{}lccc@{}}")
    print(r"\toprule")
    print(r"\textbf{Algorithm} & \textbf{Total Distance} & \textbf{AST Nodes} & \textbf{Runtime (s)} \\ \midrule")
    for name, data in results.items():
        bold = r"\textbf{" if "LLM" in name else ""
        bold_end = "}" if "LLM" in name else ""
        dist = f"{data['dist']:.2f}" if isinstance(data['dist'], float) else data['dist']
        ast_nodes = f"{data['ast']:.0f}" if isinstance(data['ast'], float) else data['ast']
        rtime = f"{data['time']:.4f}" if isinstance(data['time'], float) else data['time']
        print(f"{bold}{name}{bold_end} & {dist} & {ast_nodes} & {rtime} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()