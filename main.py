"""
main.py
=======
One entry point that runs the whole project in order:

    1. analytical.py  - theory points      -> results/analytical/*.csv
    2. simulation.py  - simulated points   -> results/simulation/*.csv
    3. plotting.py    - all figures        -> results/figures/*.png

Usage:
    python main.py                 run everything
    python main.py --skip-sim      reuse saved simulation CSVs (fast re-plot)
    python main.py --only plot     run just one step: analytical | sim | plot

All numbers (C, L, K values, load sweep, seed, run length...) live in
config.py.  Same config + same seed gives the same results every time.
"""

import argparse
import time

import config as cfg
import analytical
import simulation
import plotting


def timed(title, func):
    """Run func() and print how long the step took."""
    print(f"\n=== {title} ===")
    start = time.time()
    func()
    print(f"--- done in {time.time() - start:.1f} s")


def main():
    parser = argparse.ArgumentParser(description="M/M/1/K and M/D/1/K study")
    parser.add_argument("--only", choices=["analytical", "sim", "plot"],
                        help="run a single step instead of all three")
    parser.add_argument("--skip-sim", action="store_true",
                        help="skip the (slowest) simulation step")
    args = parser.parse_args()

    cfg.ensure_dirs()
    print(f"mu = {cfg.SERVICE_RATE:.0f} pkt/s | K = {cfg.K_VALUES} | "
          f"{len(cfg.RHO_VALUES)} load points | seed = {cfg.SEED}")

    steps = {
        "analytical": ("1/3 Analytical calculation", analytical.run_analytical_sweep),
        "sim":        ("2/3 Event simulation",        simulation.run_simulation_sweep),
        "plot":       ("3/3 Plotting figures",        plotting.make_all_figures),
    }

    if args.only:
        selected = [args.only]
    else:
        selected = ["analytical", "sim", "plot"]
        if args.skip_sim:
            selected.remove("sim")

    for key in selected:
        title, func = steps[key]
        timed(title, func)

    print(f"\nFinished. Figures are in: {cfg.FIGURE_DIR}")


if __name__ == "__main__":
    # The guard is required: simulation.py starts worker processes.
    main()