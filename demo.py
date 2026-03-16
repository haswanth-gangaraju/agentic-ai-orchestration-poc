#!/usr/bin/env python3
"""CLI entry point for the Multi-Agent Orchestration Engine demo.

Usage:
    python demo.py              # Run the full pharma demo
    python demo.py --verbose    # Run with detailed output
"""

import argparse
import os
import sys

# Allow running directly without pip install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from agentic.demo_pharma import run_pharma_demo


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Orchestration Engine - Drug Interaction Analysis Demo"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show detailed trajectory and evaluation output"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("  Multi-Agent Orchestration Engine")
    print("  Demo: Drug Interaction Risk Analysis")
    print("=" * 70)
    print()

    result = run_pharma_demo()

    # Summary
    status = "SUCCESS" if result.success else "FAILED"
    print(f"Task: {result.task_description}")
    print(f"Status: {status}")
    print(f"Subtasks completed: {len(result.outputs)}")
    if result.errors:
        print(f"Errors: {len(result.errors)}")
        for err in result.errors:
            print(f"  - {err}")
    print()

    # Show outputs
    print("-" * 70)
    print("AGENT OUTPUTS:")
    print("-" * 70)
    for task_id, output in result.outputs.items():
        print(f"\n[{task_id}]")
        print(output)
    print()

    # Trajectory
    if result.trajectory:
        traj = result.trajectory
        print("-" * 70)
        print("EXECUTION TRAJECTORY:")
        print("-" * 70)
        print(f"Total steps: {traj.total_steps}")
        print(f"Success rate: {traj.success_rate:.0%}")
        print(f"Agents used: {', '.join(traj.unique_agents)}")

        if args.verbose:
            print()
            for step in traj.steps:
                print(f"  Step {step.step_id}: [{step.agent_id}] {step.action} "
                      f"({'OK' if step.success else 'FAIL'})")

        # Quality score
        if "quality_score" in traj.metadata:
            qs = traj.metadata["quality_score"]
            print()
            print("-" * 70)
            print("QUALITY EVALUATION:")
            print("-" * 70)
            for dim, score in qs.items():
                bar = "#" * int(score * 20)
                print(f"  {dim:>15}: {score:.3f}  {bar}")

    print()
    print("=" * 70)
    print("Demo complete.")
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
