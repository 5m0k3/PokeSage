"""Which vast.ai L40S listings fit M7, and what each would really cost (docs/how_to_choose_runtime.md).

Reads vast.ai's public offer search (no API key), checks every on-demand 1x L40S offer against the M7 requirements,
and ranks the ones that pass by estimated total cost: rent + disk storage while running + download/upload fees.
    python scripts/m7/offers.py [--phase N] [--hours H] [--setups N] [--disk GB] [--all]
"""
from __future__ import annotations

import argparse
import json
import urllib.request

SEARCH = "https://console.vast.ai/api/v0/bundles/"
QUERY = {"gpu_name": {"eq": "L40S"}, "num_gpus": {"eq": 1}, "rentable": {"eq": True}, "type": "on-demand"}
SETUP_GB = 31      # one fresh setup downloads: model 19.3 + wheels 8.4 + GGUF 1.2 + bundle 0.7 + phase state (plan 20)
UPLOAD_GB = 3      # Drive sync per phase (runs, adapters, traces); estimate
# per phase: (container disk GB, box hours); estimates of 2026-11-22 from Phase 1's measurements, with the basis in
# docs/how_to_choose_runtime.md §1b. Disk can't grow after renting, so these carry a margin.
PHASES = {1: (100, 8), 2: (150, 8), 3: (120, 14), 4: (150, 7),
          # R7 base benchmark / R8 fine-tune + select / R9 test (plan 46 §3): disk GB, EST_H
          7: (100, 8), 8: (180, 30), 9: (120, 28),
          # R12 inference experiments (plan 55): base + merged + AWQ + TIES + venvs ≈ 80-110 GB peak; 8.5-9.7 h
          12: (180, 10),
          # R13 FP8+MTP stack (plan 57): base + one merged model + venvs, no AWQ/TIES; 2.2-3.4 h
          13: (150, 4)}
# max duration a listing must allow, days: the phase's fuse (1.5 x hours) must end before the instance does
MIN_DAYS_BY_PHASE = {8: 3, 9: 3, 12: 1.5, 13: 0.5}   # R12: fuse 15 h, well inside 36 h; R13: fuse 6 h inside 12 h
MIN_DAYS = 1
MIN_DISK = 200     # free disk a listing must have = the disk you will rent (main sets it from --disk / --phase)

# (field, test, what the listing must have, why); API units: MB for RAM/VRAM, GB disk, MB/s disk, Mbps net, s duration
REQUIREMENTS = [
    ("compute_cap", lambda v: v == 890, "compute capability 8.9 (L40S)", "box_checks refuses other GPUs"),
    ("gpu_ram", lambda v: v >= 45_000, "≥ 45 GB VRAM", "memory budget of plan 18 Part A"),
    ("cuda_max_good", lambda v: v >= 13.0, "max CUDA ≥ 13.0 (driver ≥ 580)", "vLLM 0.34 needs torch 2.14 (CUDA 13)"),
    ("cpu_cores_effective", lambda v: v >= 12, "≥ 12 usable vCPU", "measured R7 C 48 peak ≈ 2.5 cores busy; embedder 8 threads fixed"),
    ("cpu_ram", lambda v: v >= 60_000, "≥ 64 GB RAM", "CPU LoRA merge of a 9B model"),
    ("disk_space", lambda v: v >= MIN_DISK, "free disk ≥ the disk you rent", "models, venvs, checkpoints, merged models"),
    ("disk_bw", lambda v: v >= 1_000, "disk ≥ 1 GB/s", "every model load reads 19 GB"),
    ("inet_down", lambda v: v >= 200, "↓ ≥ 200 Mbps", "≈ 31 GB per fresh setup (≈ 21 min at 200 Mbps)"),
    ("reliability2", lambda v: v >= 0.99, "reliability ≥ 99%", "a host dropping out mid-phase"),
    ("verification", lambda v: v == "verified", "verified", "vast.ai checked the machine"),
    ("duration", lambda v: v >= MIN_DAYS * 86400, "max duration ≥ the phase's days (1; R8/R9: 3)",
     "the instance ends at its max duration"),
]


# machines seen misbehaving on our runs (not visible in a listing); docs/how_to_choose_runtime.md §4
BAD_MACHINES = {149957: "thermal throttling under load (SM clock ~48% of max, 2026-11-22)",
                154935: "SSH key file written with a non-root owner, sshd refuses every key (F76, 2 boxes on 2026-12-02)",
                24733: "slow internet: PyPI and its mirrors 0.4-1.9 MB/s, the venvs would take hours (F80, 2026-12-03)"}


def failures(o: dict) -> list[str]:
    bad = [f"known bad: {BAD_MACHINES[o['machine_id']]}"] if o.get("machine_id") in BAD_MACHINES else []
    return bad + [need for field, ok, need, _ in REQUIREMENTS if o.get(field) is None or not ok(o[field])]


def hourly(o: dict, disk: int) -> float:
    """What the UI shows: the API's dph_total leaves out the disk you pick, billed per GB-month while it exists."""
    return o["dph_total"] + (o.get("storage_cost") or 0) * disk / 730


def total(o: dict, hours: float, setups: int, disk: int) -> float:
    return (hourly(o, disk) * hours + setups * SETUP_GB * (o.get("inet_down_cost") or 0)
            + setups * UPLOAD_GB * (o.get("inet_up_cost") or 0))


def fetch() -> list[dict]:
    url = SEARCH + "?q=" + urllib.request.quote(json.dumps(QUERY))
    return json.load(urllib.request.urlopen(url, timeout=30))["offers"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", type=int, choices=sorted(PHASES), help="cost one phase: its disk and hours, 1 setup")
    ap.add_argument("--hours", type=float, help="box hours (default: the phase's, else 37 for the whole run)")
    ap.add_argument("--setups", type=int, help="fresh setups (default: 1 with --phase, else 4)")
    ap.add_argument("--disk", type=int, help="container disk you will rent, GB (default: the phase's, else 150)")
    ap.add_argument("--all", action="store_true", help="also list the offers that fail, with the reasons")
    a = ap.parse_args()
    pd, ph = PHASES.get(a.phase, (150, 37))
    a.disk, a.hours = a.disk or pd, a.hours or ph
    a.setups = a.setups or (1 if a.phase else 4)
    global MIN_DISK, MIN_DAYS
    MIN_DISK, MIN_DAYS = a.disk, MIN_DAYS_BY_PHASE.get(a.phase, 1)
    offers = fetch()
    ok = sorted((o for o in offers if not failures(o)), key=lambda o: total(o, a.hours, a.setups, a.disk))
    print(f"{len(offers)} on-demand 1x L40S offers; {len(ok)} pass. Estimate: {a.hours:g} box hours, {a.setups} setups.\n")
    head = f"{'machine':>8} {'offer':>9} {'where':<16} {'$/h':>6} {'$ total':>8} {'↓$/GB':>6} {'vCPU':>4} {'RAM':>4} " \
           f"{'disk':>5} {'↓Mbps':>6} {'rel%':>6} {'drv':>7}"
    print(head)
    for o in ok:
        print(f"{o['machine_id']:>8} {o['id']:>9} {o['geolocation'][:16]:<16} {hourly(o, a.disk):>6.3f} "
              f"{total(o, a.hours, a.setups, a.disk):>8.2f} {o.get('inet_down_cost') or 0:>6.3f} "
              f"{o['cpu_cores_effective']:>4.0f} {o['cpu_ram'] / 1024:>4.0f} {o['disk_space']:>5.0f} "
              f"{o['inet_down']:>6.0f} {o['reliability2'] * 100:>6.2f} {o['driver_version']:>7}")
    if a.all:
        print("\nFailing:")
        for o in sorted(offers, key=lambda o: o["dph_total"]):
            if f := failures(o):
                print(f"{o['machine_id']:>8} {o['geolocation'][:16]:<16} ${hourly(o, a.disk):.3f}/h  " + "; ".join(f))


if __name__ == "__main__":
    main()
