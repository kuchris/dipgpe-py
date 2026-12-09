"""Adaptive multilevel splitting (AMS) for rare transitions of batched Markov chains.

Generalized AMS in discrete time (Brehier, Gazeau, Goudenege, Lelievre & Rousset, Ann. Appl.
Probab. 26, 3559 (2016)): for chains started from given states, the estimate of
p = P(reach B before A) is unbiased whatever the importance function and the number of
replicas. Here the importance function xi is quantized to steps of ``delta``. A replica's level
is the highest quantized xi along its path (infinite once it reaches B). Each iteration kills
the replicas at or below the k-th lowest level z and restarts each from a random survivor's
state at the first time that survivor's level exceeded z (stored when it happened), with fresh
noise. p is estimated by prod(1 - K_j / N) x (fraction in B at the end).

The chain is advanced by ``advance(x)`` (one step of the chain, on a batch of states) and
classified by ``classify(x) -> (xi, in_A, in_B)`` (CPU tensors). Several independent AMS runs
proceed together, and every excursion batch is refilled as trajectories end, so that the
device sees large batches.
"""

from __future__ import annotations

import math
import random

import torch


class Pool:
    """States stored on the device in a fixed-capacity buffer, addressed by integer handles."""

    def __init__(self, capacity, shape, dtype, device):
        self.data = torch.empty((capacity, *shape), dtype=dtype, device=device)
        self.free = list(range(capacity - 1, -1, -1))

    def put(self, x):
        if x.shape[0] > len(self.free):
            raise MemoryError(f"AMS pool full ({self.data.shape[0]} states); raise pool_capacity")
        idx = [self.free.pop() for _ in range(x.shape[0])]
        self.data[torch.tensor(idx, device=self.data.device)] = x
        return idx

    def get(self, idx):
        return self.data[torch.tensor(idx, device=self.data.device)]

    def release(self, idx):
        self.free.extend(idx)

    @property
    def used(self):
        return self.data.shape[0] - len(self.free)


def excursions(pool, starts, advance, classify, delta, batch, dt):
    """Run every start (pool handle, level, time) until it enters A or B.

    Returns per start: ``levels`` (max quantized xi, inf if B was reached), ``records`` (list of
    (level, handle, time) at each new level, the start's own state first), ``in_B`` and the
    final time; plus the number of chain steps taken (summed over trajectories)."""
    n = len(starts)
    levels = [s[1] for s in starts]
    times = [s[2] for s in starts]
    first = pool.put(pool.get([s[0] for s in starts])) if n else []
    records = [[(starts[i][1], first[i], starts[i][2])] for i in range(n)]
    in_B = [False] * n
    queue, active, x, steps = list(range(n)), [], None, 0
    while queue or active:
        if queue and len(active) < batch:
            take, queue = queue[: batch - len(active)], queue[batch - len(active):]
            xn = pool.get([records[i][0][1] for i in take])
            x = xn if x is None else torch.cat([x, xn])
            active += take
        x = advance(x)
        steps += len(active)
        xi, a, b = classify(x)
        q = torch.floor(xi / delta) * delta
        lev = torch.tensor([levels[i] for i in active], dtype=q.dtype)
        up = (q > lev + 1e-12) & ~a & ~b
        if up.any():
            sel = torch.nonzero(up).flatten().tolist()
            handles = pool.put(x[torch.tensor(sel, device=x.device)])
            for h, j in zip(handles, sel):
                i = active[j]
                levels[i] = float(q[j])
                records[i].append((levels[i], h, times[i] + dt))
        done = (a | b).tolist()
        for j, i in enumerate(active):
            times[i] += dt
            if b[j]:
                in_B[i], levels[i] = True, math.inf
        if any(done):
            keep = [j for j, d in enumerate(done) if not d]
            x = x[torch.tensor(keep, device=x.device, dtype=torch.long)]
            active = [active[j] for j in keep]
    return levels, records, in_B, times, steps


def ams(start_states, n_rep, k, advance, classify, delta, *, dt=1.0, batch=4000, pool_capacity=200_000,
        seed=0, log=None, max_iter=100_000):
    """Run len(start_states) // n_rep independent AMS estimates of p = P(reach B before A).

    ``start_states``: batch of initial states (one per replica, runs in consecutive blocks of
    n_rep); ``k``: replicas killed per iteration (at least; ties at the level are all killed).
    Returns a dict with per-run ``p``, ``iterations``, ``extinct``, the mean duration of the
    paths that reached B (``reactive_time``), the chain steps taken and the pool use."""
    R = start_states.shape[0] // n_rep
    rng = random.Random(seed)
    pool = Pool(pool_capacity, tuple(start_states.shape[1:]), start_states.dtype, start_states.device)
    xi0 = classify(start_states)[0]
    q0 = (torch.floor(xi0 / delta) * delta).tolist()
    handles = pool.put(start_states[: R * n_rep])
    levels, records, in_B, times, steps = excursions(pool, [(handles[i], q0[i], 0.0) for i in range(R * n_rep)],
                                                     advance, classify, delta, batch, dt)
    pool.release(handles)
    logw = [0.0] * R
    iterations = [0] * R
    status = ["running"] * R
    peak = pool.used
    for it in range(max_iter):
        starts, slots = [], []
        for r in range(R):
            if status[r] != "running":
                continue
            ids = range(r * n_rep, (r + 1) * n_rep)
            lv = sorted(levels[i] for i in ids)
            z = lv[k - 1]
            if math.isinf(z):
                status[r] = "done"
                continue
            killed = [i for i in ids if levels[i] <= z]
            survivors = [i for i in ids if levels[i] > z]
            if not survivors:
                status[r], logw[r] = "extinct", -math.inf
                continue
            logw[r] += math.log(1 - len(killed) / n_rep)
            iterations[r] += 1
            for i in killed:
                j = rng.choice(survivors)
                level, handle, t = next(rc for rc in records[j] if rc[0] > z)
                starts.append((handle, level, t))
                slots.append(i)
            for i in survivors:                                    # records at or below z are never needed again
                drop = [rc for rc in records[i] if rc[0] <= z]
                if drop:
                    pool.release([rc[1] for rc in drop])
                    records[i] = [rc for rc in records[i] if rc[0] > z]
        if not starts:
            break
        lv, rc, ib, tm, st = excursions(pool, starts, advance, classify, delta, batch, dt)
        steps += st
        for i in slots:                                            # free the killed replicas' paths
            pool.release([h for _, h, _ in records[i]])
        for s, i in enumerate(slots):
            levels[i], records[i], in_B[i], times[i] = lv[s], rc[s], ib[s], tm[s]
        peak = max(peak, pool.used)
        if log:
            log(it, sum(st_ == "running" for st_ in status), len(starts), pool.used)
    p, reactive = [], []
    for r in range(R):
        ids = range(r * n_rep, (r + 1) * n_rep)
        nb = sum(in_B[i] for i in ids)
        p.append(0.0 if status[r] == "extinct" else math.exp(logw[r]) * nb / n_rep)
        tb = [times[i] for i in ids if in_B[i]]
        reactive.append(sum(tb) / len(tb) if tb else math.nan)
    return {"p": p, "iterations": iterations, "extinct": [s == "extinct" for s in status],
            "reactive_time": reactive, "steps": steps, "pool_peak": peak}
