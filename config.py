"""
config.py
=========
Central configuration for the packet-switching node project:
    Analytical + simulation study of M/M/1/K and M/D/1/K queues.

Every other module (parameter calculation, event simulation, plotting)
imports its constants from here, so you only change numbers in ONE place.
"""

import os

# ----------------------------------------------------------------------
# 1. Reproducibility
# ----------------------------------------------------------------------
# One global seed. The simulator calls random.seed(SEED) (or builds an
# RNG from it) before every run, so the same config gives the same results.
SEED = 2026

# ----------------------------------------------------------------------
# 2. Physical / link parameters
# ----------------------------------------------------------------------
LINK_CAPACITY_BPS = 10_000_000      # C: outgoing link capacity, 10 Mbps (bit/s)
MEAN_PACKET_BITS = 8000             # L-bar: mean packet length, 1000 bytes (bits)

# Derived service quantities (kept here so everyone uses identical values)
MEAN_SERVICE_TIME = MEAN_PACKET_BITS / LINK_CAPACITY_BPS   # Ts = L/C = 0.8 ms (s)
SERVICE_RATE = LINK_CAPACITY_BPS / MEAN_PACKET_BITS        # mu = C/L = 1250 packets/s

# ----------------------------------------------------------------------
# 3. Queue structure
# ----------------------------------------------------------------------
NUM_SERVERS = 1                     # single output link, FIFO discipline

# System capacity K = packets in service + packets waiting.
# One curve per K on every graph.
K_VALUES = [1, 5, 15, 50]

def buffer_size(k):
    """Waiting-room size Q = K - 1 (one slot is the packet being transmitted)."""
    return k - 1

# ----------------------------------------------------------------------
# 4. Load sweep
# ----------------------------------------------------------------------
# rho = lambda / mu. We keep C, L, mu fixed and vary lambda = rho * mu.
RHO_MIN = 0.1
RHO_MAX = 1.5
RHO_STEP = 0.05                     # 29 points; use 0.1 for a quicker run

# round() avoids floating-point drift such as 0.30000000000000004
RHO_VALUES = [round(RHO_MIN + i * RHO_STEP, 4)
              for i in range(int(round((RHO_MAX - RHO_MIN) / RHO_STEP)) + 1)]

def arrival_rate(rho):
    """Poisson arrival rate lambda (packets/s) for a given load rho."""
    return rho * SERVICE_RATE       # 0.1 -> 125 pkt/s ... 1.5 -> 1875 pkt/s

# Optional extra experiment from the topic: fixed load, sweep K instead.
RHO_FIXED_FOR_BUFFER_SWEEP = 0.90

# ----------------------------------------------------------------------
# 5. Queue models to study
# ----------------------------------------------------------------------
# Key = short id used in code/filenames.
# service = how packet length (hence service time) is generated in simulation:
#   "exponential"   -> L ~ Exp(mean L-bar)   => M/M/1/K
#   "deterministic" -> L = L-bar always      => M/D/1/K
MODELS = {
    "MM1K": {"label": "M/M/1/K", "service": "exponential"},
    "MD1K": {"label": "M/D/1/K", "service": "deterministic"},
}

# ----------------------------------------------------------------------
# 6. Simulation settings
# ----------------------------------------------------------------------
# Simulated time per (model, K, rho) point, in seconds.
# At 1250 pkt/s, 200 s is roughly 25k-240k packets per point: smooth curves.
SIM_TIME = 200.0

# Initial transient to throw away (system starts empty, which biases stats).
WARMUP_TIME = 10.0

# Independent replications per point, averaged to reduce noise.
# Replication r uses seed SEED + r (+ a per-point offset in the simulator).
NUM_REPLICATIONS = 3

# ----------------------------------------------------------------------
# 7. Output locations
# ----------------------------------------------------------------------
# Raw numbers are saved as CSV (points only); plotting reads them later,
# so the figure style can change without re-running the simulation.
OUTPUT_DIR = "results"
ANALYTIC_DIR = os.path.join(OUTPUT_DIR, "analytical")
SIM_DIR = os.path.join(OUTPUT_DIR, "simulation")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

# The four metrics requested in the topic (column names in the CSV files).
METRICS = [
    "loss_prob",        # packet loss (blocking) probability, in % when plotted
    "avg_packets",      # average number of packets in system, N
    "avg_delay_ms",     # average time in system, T, in milliseconds
    "throughput_pps",   # packets leaving the system per second
    "throughput_mbps",  # same, expressed in Mbit/s (= pps * L / 1e6)
]

def ensure_dirs():
    """Create output folders if missing (call once at program start)."""
    for d in (OUTPUT_DIR, ANALYTIC_DIR, SIM_DIR, FIGURE_DIR):
        os.makedirs(d, exist_ok=True)


if __name__ == "__main__":
    # Quick sanity check: run `python config.py`
    print(f"mu = {SERVICE_RATE:.1f} pkt/s, Ts = {MEAN_SERVICE_TIME*1000:.2f} ms")
    print(f"K values: {K_VALUES}  (buffers Q = {[buffer_size(k) for k in K_VALUES]})")
    print(f"{len(RHO_VALUES)} load points: {RHO_VALUES[0]} .. {RHO_VALUES[-1]}")
    print(f"lambda range: {arrival_rate(RHO_VALUES[0]):.0f} .. "
          f"{arrival_rate(RHO_VALUES[-1]):.0f} pkt/s")