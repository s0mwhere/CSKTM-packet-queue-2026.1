"""
analytical.py
==============
Analytical ("parameter calculation") part of the project.

Given a model (M/M/1/K or M/D/1/K), a capacity K and a load rho, compute the
four requested metrics:
    - packet loss probability          (loss_prob, a fraction 0..1)
    - average packets in system   N    (avg_packets)
    - average time in system      T    (avg_delay_ms, milliseconds)
    - throughput                       (throughput_pps and throughput_mbps)

Both models are reduced to the same thing: a probability distribution
p_0 .. p_K of "number of packets in the system" as seen by an arriving
packet (PASTA: Poisson arrivals see time averages).  Once p is known:
    loss         = p_K                               (arrival finds system full)
    lambda_eff   = lambda * (1 - p_K)                (accepted packet rate)
    N            = sum(n * p_n)
    T            = N / lambda_eff                    (Little's law, enclosed system)
    throughput   = lambda_eff packets/s  (= lambda_eff * L bit/s)

Only the way p is obtained differs:
    M/M/1/K : closed-form birth-death solution  p_n ~ rho^n
    M/D/1/K : embedded Markov chain at departure instants (no simple closed form)

Run `python analytical.py` to compute and save the whole analytical sweep.
"""

import csv
import os

import numpy as np

import config as cfg

# Column order used by BOTH the analytical and the simulation CSV files,
# so the plotting code can read either one the same way.
CSV_COLUMNS = ["model", "K", "rho", "lam"] + cfg.METRICS


# ----------------------------------------------------------------------
# M/M/1/K  - birth-death process (lecture eq. 3.49 - 3.54)
# ----------------------------------------------------------------------
def mm1k_distribution(rho, K):
    """
    State probabilities p_0..p_K of M/M/1/K.

    Balance equations give p_n = rho^n * p_0.  Normalising numerically
    (instead of using the (1-rho)/(1-rho^(K+1)) formula) also handles
    rho == 1 automatically, where every state has probability 1/(K+1).
    """
    weights = np.array([rho ** n for n in range(K + 1)])
    return weights / weights.sum()


# ----------------------------------------------------------------------
# M/D/1/K  - embedded Markov chain at departure instants
# ----------------------------------------------------------------------
def poisson_pmf(mean, n_max):
    """P(X = j) for j = 0..n_max, X ~ Poisson(mean), via a stable recurrence."""
    pmf = [np.exp(-mean)]
    for j in range(1, n_max + 1):
        pmf.append(pmf[-1] * mean / j)
    return pmf


def md1k_distribution(rho, K):
    """
    State probabilities p_0..p_K of M/D/1/K.

    Step 1 - embedded chain.  Look at the system just after each departure.
             It holds i = 0..K-1 packets (at most K-1, because the departing
             packet leaves one slot free).  During one deterministic service
             time (1/mu) the number of arrivals is Poisson(rho), so
                 a_j = e^-rho * rho^j / j!
             From state i >= 1 the next departure leaves  i - 1 + arrivals
             packets; from state 0 the system first waits for one arrival,
             so it behaves like state 1.  The result is capped at K-1
             (extra arrivals are dropped).
    Step 2 - solve pi = pi * P for the departure-instant distribution pi.
    Step 3 - convert to the time-average / arrival-instant distribution:
                 p_n = pi_n / (pi_0 + rho)         n = 0..K-1
                 p_K = 1 - 1 / (pi_0 + rho)
             (standard M/G/1/K result; see e.g. Gross & Harris).
    """
    m = K  # number of embedded-chain states: 0..K-1

    # Special case K = 1: chain has a single state, pi_0 = 1.
    if m == 1:
        pi = np.array([1.0])
    else:
        a = poisson_pmf(rho, m)
        P = np.zeros((m, m))
        for i in range(m):
            base = max(i - 1, 0)          # packets left if zero arrivals occur
            for j in range(base, m - 1):  # j arrivals-from-base, below the cap
                P[i, j] = a[j - base]
            # all remaining probability mass is lumped into the cap state K-1
            P[i, m - 1] = max(0.0, 1.0 - P[i, :m - 1].sum())

        # Solve pi (P - I) = 0 with sum(pi) = 1:
        # replace the last (redundant) equation by the normalisation.
        A = P.T - np.eye(m)
        A[-1, :] = 1.0
        b = np.zeros(m)
        b[-1] = 1.0
        pi = np.linalg.solve(A, b)

    denom = pi[0] + rho
    p = np.zeros(K + 1)
    p[:K] = pi / denom
    p[K] = 1.0 - 1.0 / denom
    return p


# ----------------------------------------------------------------------
# Metrics from a state distribution
# ----------------------------------------------------------------------
def metrics_from_distribution(p, rho, K):
    """Turn p_0..p_K into the four graph values (see module docstring)."""
    lam = cfg.arrival_rate(rho)

    loss = p[K]                                   # blocking probability
    lam_eff = lam * (1.0 - loss)                  # accepted packets per second
    n_avg = float(np.dot(np.arange(K + 1), p))    # E[N]
    t_avg = n_avg / lam_eff                       # Little's law, seconds

    return {
        "loss_prob": loss,
        "avg_packets": n_avg,
        "avg_delay_ms": t_avg * 1000.0,
        "throughput_pps": lam_eff,
        "throughput_mbps": lam_eff * cfg.MEAN_PACKET_BITS / 1e6,
    }


def analytical_point(model_key, K, rho):
    """
    One analytical data point for (model, K, rho).
    The model's 'service' field in config decides which distribution to use.
    """
    service = cfg.MODELS[model_key]["service"]
    if service == "exponential":
        p = mm1k_distribution(rho, K)
    elif service == "deterministic":
        p = md1k_distribution(rho, K)
    else:
        raise ValueError(f"unknown service type: {service}")

    row = {"model": model_key, "K": K, "rho": rho, "lam": cfg.arrival_rate(rho)}
    row.update(metrics_from_distribution(p, rho, K))
    return row


# ----------------------------------------------------------------------
# Saving (also reused by the simulator so both CSVs have the same layout)
# ----------------------------------------------------------------------
def save_points(path, rows):
    """Write a list of result dicts to CSV (raw points only, no plotting)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def run_analytical_sweep():
    """Loop over models x K x rho; save one CSV per model."""
    cfg.ensure_dirs()
    for model_key in cfg.MODELS:
        rows = [analytical_point(model_key, K, rho)
                for K in cfg.K_VALUES
                for rho in cfg.RHO_VALUES]
        path = os.path.join(cfg.ANALYTIC_DIR, f"{model_key}.csv")
        save_points(path, rows)
        print(f"saved {len(rows)} points -> {path}")


if __name__ == "__main__":
    run_analytical_sweep()