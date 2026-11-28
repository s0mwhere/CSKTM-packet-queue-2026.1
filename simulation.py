"""
simulation.py
=============
Discrete-event simulation of a packet-switching output port:
a single FIFO server (the link) with total capacity K packets
(1 in service + K-1 waiting).  Packets arriving to a full system are dropped.

Two models are simulated with the SAME code, differing only in how a packet's
length (hence its transmission time) is drawn:
    M/M/1/K : length ~ Exponential(mean L-bar)
    M/D/1/K : length = L-bar (constant)

The file has two layers:
    1. simulate_once()          - the event loop for ONE (model, K, rho, seed)
    2. run_simulation_sweep()   - loops over models x K x rho x replications,
                                  averages replications, saves CSV points.

Output CSVs have exactly the same columns as the analytical ones
(see analytical.CSV_COLUMNS), so the plotting code treats both alike.

Run `python simulation.py` to execute the whole sweep.
"""

import math
import os
import random
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import config as cfg
from analytical import save_points

INF = float("inf")


# ----------------------------------------------------------------------
# 1. Event loop for a single simulation run
# ----------------------------------------------------------------------
def simulate_once(model_key, K, rho, seed):
    """
    Simulate one run of length cfg.SIM_TIME and return the four metrics.

    Only two kinds of events exist, so instead of a general event list we just
    keep the time of the next arrival and the time of the next departure and
    always process whichever comes first.

    Statistics are collected only after cfg.WARMUP_TIME so the empty-system
    start-up does not bias the averages.
    """
    service_kind = cfg.MODELS[model_key]["service"]
    lam = cfg.arrival_rate(rho)               # Poisson arrival rate (packets/s)
    C = cfg.LINK_CAPACITY_BPS
    L = cfg.MEAN_PACKET_BITS
    t_warm, t_end = cfg.WARMUP_TIME, cfg.SIM_TIME

    # Two independent random streams from the same seed:
    #   - arrivals use the first, packet lengths the second.
    # So M/M/1/K and M/D/1/K see the *identical* arrival times for a given
    # seed (common random numbers), which makes their comparison fairer.
    arr_rng = random.Random(seed)
    len_rng = random.Random(f"len-{seed}")

    def draw_service_time():
        """Transmission time Ts = length / C of a newly generated packet."""
        if service_kind == "exponential":
            bits = len_rng.expovariate(1.0 / L)   # mean L bits
        else:
            bits = L                              # fixed-size packets
        return bits / C

    # ---- simulation state ----
    n = 0                       # packets in system (in service + waiting)
    waiting = deque()           # (arrival_time, service_time) of queued packets
    in_service_arrival = 0.0    # arrival time of the packet being transmitted
    next_arrival = arr_rng.expovariate(lam)
    next_departure = INF        # server idle at start
    last_t = 0.0                # time of the previous event (for area under n(t))

    # ---- statistics (measurement window = [t_warm, t_end]) ----
    area_n = 0.0                # integral of n(t) dt  -> time-average N
    arrivals = drops = departures = 0
    delay_sum = 0.0
    delay_count = 0

    def add_area(t):
        """Add n * (time since last event) to the integral, inside the window."""
        nonlocal area_n, last_t
        lo, hi = max(last_t, t_warm), min(t, t_end)
        if hi > lo:
            area_n += n * (hi - lo)
        last_t = t

    while True:
        now = min(next_arrival, next_departure)
        if now >= t_end:
            add_area(t_end)                 # close the last interval
            break
        add_area(now)                       # n is still the value before this event

        if next_arrival < next_departure:
            # ---------------- ARRIVAL ----------------
            svc = draw_service_time()       # packet length is drawn for every arrival
            if now >= t_warm:
                arrivals += 1
            if n >= K:
                # system full -> packet is dropped (blocking)
                if now >= t_warm:
                    drops += 1
            else:
                if n == 0:
                    # server idle: start transmitting immediately
                    in_service_arrival = now
                    next_departure = now + svc
                else:
                    waiting.append((now, svc))
                n += 1
            next_arrival = now + arr_rng.expovariate(lam)
        else:
            # ---------------- DEPARTURE ----------------
            if now >= t_warm:
                departures += 1
            # only count delay of packets that arrived inside the window
            if in_service_arrival >= t_warm:
                delay_sum += now - in_service_arrival
                delay_count += 1
            n -= 1
            if waiting:
                # start transmitting the head-of-line packet
                in_service_arrival, svc = waiting.popleft()
                next_departure = now + svc
            else:
                next_departure = INF        # server becomes idle

    window = t_end - t_warm
    throughput_pps = departures / window
    return {
        "loss_prob": drops / arrivals if arrivals else 0.0,
        "avg_packets": area_n / window,
        "avg_delay_ms": (delay_sum / delay_count * 1000.0) if delay_count else math.nan,
        "throughput_pps": throughput_pps,
        "throughput_mbps": throughput_pps * L / 1e6,
    }


# ----------------------------------------------------------------------
# 2. Sweep over models x K x rho x replications
# ----------------------------------------------------------------------
def make_seed(rep, k_index, rho_index):
    """
    Deterministic seed for one run (no use of Python's randomised hash()).
    It does NOT depend on the model, so both models share arrival times.
    """
    return cfg.SEED + rep * 1_000_003 + k_index * 10_007 + rho_index * 101


def _worker(task):
    """Top-level function (needed for multiprocessing) running one task."""
    model_key, K, rho, seed = task
    return simulate_once(model_key, K, rho, seed)


def run_simulation_sweep(workers=None):
    """
    Run every (model, K, rho) point NUM_REPLICATIONS times, average the
    replications, and save one CSV per model in cfg.SIM_DIR.

    Each run has its own fixed seed, so the results are identical whether the
    runs execute serially or in parallel.
    """
    cfg.ensure_dirs()
    workers = workers or os.cpu_count() or 1

    for model_key in cfg.MODELS:
        # Build the list of runs for this model.
        tasks, keys = [], []
        for ki, K in enumerate(cfg.K_VALUES):
            for ri, rho in enumerate(cfg.RHO_VALUES):
                for rep in range(cfg.NUM_REPLICATIONS):
                    tasks.append((model_key, K, rho, make_seed(rep, ki, ri)))
                    keys.append((K, rho))

        print(f"[{cfg.MODELS[model_key]['label']}] running {len(tasks)} runs "
              f"on {workers} worker(s)...")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_worker, tasks, chunksize=4))

        # Average the replications of each (K, rho) point, keeping sweep order.
        rows = []
        n_rep = cfg.NUM_REPLICATIONS
        for i in range(0, len(tasks), n_rep):
            K, rho = keys[i]
            group = results[i:i + n_rep]
            row = {"model": model_key, "K": K, "rho": rho,
                   "lam": cfg.arrival_rate(rho)}
            for metric in cfg.METRICS:
                vals = [r[metric] for r in group if not math.isnan(r[metric])]
                row[metric] = sum(vals) / len(vals) if vals else math.nan
            rows.append(row)

        path = os.path.join(cfg.SIM_DIR, f"{model_key}.csv")
        save_points(path, rows)
        print(f"saved {len(rows)} points -> {path}")


if __name__ == "__main__":
    run_simulation_sweep()