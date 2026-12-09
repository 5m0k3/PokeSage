"""Watch vast.ai for an L40S deal (docs/how_to_choose_runtime.md): check every 30 s, alert when a listing passes the
M7 minimums (offers.py) and costs under --max-hourly including storage. --auto-rent rents it and pauses it.
    caffeinate -i .venv/bin/python scripts/m7/deal_watch.py --minutes 60
    caffeinate -i .venv/bin/python scripts/m7/deal_watch.py --until 23:30 --auto-rent
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import offers  # scripts/m7/offers.py: the minimums, the price model and the search (same folder)

KEY_FILE = Path.home() / ".config" / "vastai" / "vast_api_key"    # Mac-only account key; never printed or logged
TOPIC_FILE = Path.home() / ".config" / "deal_watch" / "ntfy_topic"  # ntfy topic = a secret name; never printed or logged
LOG = Path(__file__).resolve().parents[2] / "logs" / "deal_watch.log"
CANCEL_FILE = LOG.parent / "cancel_pause"  # `touch` it during the pause window to keep the GPU on
LABEL = "deal-watch"   # every instance this script rents carries it; the rent guard looks for it
TB_FEE = 0.005         # $/GB: "< $5/TB", checked for download and for upload
REALERT_S = 300        # a deal still listed is announced again after 5 min
BLIND_AFTER = 3        # failed searches in a row before the "watcher blind" alert
PAUSE_AFTER_S = 300    # auto-rent pauses the new instance 5 min after renting it
POLL_S = 30            # user, 2026-12-03: cheap offers go within a minute
# on-start from docs/how_to_choose_runtime.md §5: downloads the model so it is cached when the GPU starts
ONSTART = ("HF_XET_HIGH_PERFORMANCE=1 hf download Qwen/Qwen3.5-9B "
           "--revision c202236235762e1c871ad0ccb60c8ee5ba337b9a >/dev/null 2>&1 &")


@dataclass
class State:
    seen: dict = field(default_factory=dict)  # offer id -> time of its last alert
    fails: int = 0                            # searches failed in a row
    rented: bool = False                      # one rent attempt per run, success or not


def deal(o: dict, disk: int, max_hourly: float) -> bool:
    offers.MIN_DISK = disk  # the free-disk minimum is the disk you rent
    fees = [o.get("inet_down_cost"), o.get("inet_up_cost")]
    return (not offers.failures(o) and offers.hourly(o, disk) < max_hourly
            and all(f is not None and f < TB_FEE for f in fees))


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def notify(title: str, body: str) -> bool:
    body = body.replace('"', "'")  # keeps the AppleScript string below valid
    ok = True
    try:  # the exception name only: its message could contain the topic URL
        topic = TOPIC_FILE.read_text().strip()
        req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=body.encode(),
                                     headers={"Title": title, "Priority": "urgent", "Tags": "rotating_light"})
        urllib.request.urlopen(req, timeout=15).close()
    except Exception as e:
        ok = False
        log(f"notify: ntfy failed ({type(e).__name__}); banner and log still written")
    if sys.platform == "darwin":
        # osascript exits 0 even when macOS hides the banner, so the spoken title is the backup
        banner = subprocess.run(["osascript", "-e", f'display notification "{body}" with title "{title}" sound name "Glass"'],
                                check=False)
        if banner.returncode:
            log(f"banner failed (osascript exit {banner.returncode})")
        # a dialog stays on screen until you click OK; started in the background so polling goes on
        subprocess.Popen(["osascript", "-e", f'display dialog "{body}" with title "{title}" buttons {{"OK"}} '
                                             'default button "OK" with icon caution'])
        subprocess.run(["say", title], check=False)
    return ok


def vast(method: str, path: str, body=None):
    req = urllib.request.Request(
        "https://console.vast.ai" + path, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + KEY_FILE.read_text().strip(), "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def rent(o: dict, disk: int) -> int:
    # the same body the vastai CLI sends for "create instance" (PUT /asks/{offer}/); returns the instance id
    body = {"client_id": "me", "image": "vastai/pytorch:cuda-13.2.1-auto",  # untagged = CUDA 12.1 on some hosts (R8); setup.sh needs nvcc >= 12.8
            "disk": disk, "label": LABEL, "runtype": "ssh",
            "onstart": ONSTART}
    return vast("PUT", f"/api/v0/asks/{o['id']}/", body)["new_contract"]


def set_state(iid: int, state: str) -> None:
    vast("PUT", f"/api/v0/instances/{iid}/", {"state": state})


def my_rentals() -> list[dict]:
    rows = vast("GET", "/api/v1/instances/?limit=100")["instances"]  # shortcut: first 100 instances, upgrade past 100
    return [r for r in rows if r.get("label") == LABEL]


def wait_for_pause(seconds: float) -> bool:
    """Wait up to `seconds`. True if the cancel file appeared first (keep the GPU on)."""
    end = time.time() + seconds
    while time.time() < end:
        if CANCEL_FILE.exists():
            return True
        time.sleep(1)
    return False


def poll(st: State, args: argparse.Namespace, now: float, *, fetch=offers.fetch, notify=notify, rent=rent,
         set_state=set_state, rentals=my_rentals, wait=wait_for_pause) -> bool:
    """One check. Returns True once an instance is rented: the watch then ends (no more alerts)."""
    try:
        listed = fetch()
        st.fails = 0
    except Exception as e:
        st.fails += 1
        log(f"search failed ({st.fails} in a row): {type(e).__name__}")
        if st.fails == BLIND_AFTER:
            notify("Deal watcher blind", f"{BLIND_AFTER} searches failed in a row: vast.ai unreachable")
        return False
    passing = [o for o in listed if deal(o, args.disk, args.max_hourly)]
    best = min((offers.hourly(o, args.disk) for o in passing), default=None)
    log(f"poll: {len(listed)} L40S listed, {len(passing)} deal(s)" + (f", best ${best:.3f}/h" if best else ""))
    for o in passing:
        if o["id"] not in st.seen or now - st.seen[o["id"]] >= REALERT_S:
            st.seen[o["id"]] = now
            msg = (f"m:{o['machine_id']} offer {o['id']} {o['geolocation']}: ${offers.hourly(o, args.disk):.3f}/h "
                   f"incl {args.disk} GB, down ${o['inet_down_cost'] * 1000:.2f}/TB up ${o['inet_up_cost'] * 1000:.2f}/TB")
            notify("ACT NOW: L40S deal", msg)
            log("ALERT " + msg)
    listed_ids = {o["id"] for o in passing}
    for oid in [k for k in st.seen if k not in listed_ids]:
        log(f"gone: offer {oid}")
        del st.seen[oid]
    if args.auto_rent and passing and not st.rented:
        st.rented = True  # never a second attempt this run, even after a failure
        o = min(passing, key=lambda x: offers.hourly(x, args.disk))
        if args.dry_run:
            log(f"dry run: would rent offer {o['id']}")
            return False
        try:
            if rentals():
                raise RuntimeError("a deal-watch instance already exists; not renting")
            iid = rent(o, args.disk)
        except Exception as e:
            notify("Rent failed", f"offer {o['id']}: {type(e).__name__}: {e}")
            return False  # no instance: keep watching, you can still rent by hand
        log(f"rented instance {iid} from offer {o['id']}; " + ("keeping it running" if args.keep_running
                                                              else f"pausing in {PAUSE_AFTER_S // 60} min"))
        if args.keep_running:
            notify("Rented, GPU running", f"instance {iid}: watch ended, no more alerts")
            return True
        CANCEL_FILE.unlink(missing_ok=True)  # a leftover file from an older run must not cancel this pause
        keep = False
        try:
            keep = wait(PAUSE_AFTER_S)  # the GPU bills during this wait; True = you cancelled the pause
        finally:  # also on Ctrl-C: an unpaused GPU must not keep billing
            if keep:
                log(f"pause cancelled: instance {iid} keeps running")
                notify("Rented, GPU running", f"instance {iid}: pause cancelled, GPU stays on")
            else:
                try:
                    set_state(iid, "stopped")
                    log(f"paused instance {iid}")
                    notify("Rented and paused", f"instance {iid}: paused {PAUSE_AFTER_S // 60} min after rent, "
                           "storage-only billing; watch ended, no more alerts")
                except Exception as e:
                    log(f"instance {iid} NOT paused ({type(e).__name__}): GPU is billing")
                    notify("Rented, NOT paused", f"instance {iid} is billing GPU ({type(e).__name__}): stop or destroy it")
        return True
    return False


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-hourly", type=float, default=0.50, help="running price cap in $/h, storage included (0.50)")
    ap.add_argument("--disk", type=int, default=150, help="container disk GB you will rent; storage is priced at it (150)")
    ap.add_argument("--phase", type=int, choices=sorted(offers.PHASES),
                    help="M7 phase (7/8/9 = R7/R8/R9): its disk and minimum duration (offers.py), overrides --disk")
    span = ap.add_mutually_exclusive_group()
    span.add_argument("--minutes", type=float, default=60, help="run this many minutes (60)")
    span.add_argument("--until", help="run until this local time, HH:MM")
    ap.add_argument("--auto-rent", action="store_true", help="rent the cheapest deal that passes, pause it 5 min later (off)")
    ap.add_argument("--keep-running", action="store_true", help="with --auto-rent: leave the GPU on, do not pause")
    ap.add_argument("--once", action="store_true", help="one poll, then exit")
    ap.add_argument("--dry-run", action="store_true", help="with --auto-rent: log what would be rented, rent nothing")
    return ap


def apply_phase(args) -> None:
    """--phase N: the phase's disk and minimum duration from offers.py (one source for both scripts)."""
    if getattr(args, "phase", None):
        args.disk, offers.MIN_DAYS = offers.PHASES[args.phase][0], offers.MIN_DAYS_BY_PHASE.get(args.phase, 1)


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    apply_phase(args)
    if args.keep_running and not args.auto_rent:
        ap.error("--keep-running needs --auto-rent")
    start = time.time()
    if args.until:
        end = datetime.combine(datetime.now().date(), datetime.strptime(args.until, "%H:%M").time()).timestamp()
        if end < start:
            ap.error("--until is already past today")
    else:
        end = start + args.minutes * 60
    st = State()
    log(f"watching until {datetime.fromtimestamp(end):%H:%M}: under ${args.max_hourly:.2f}/h incl {args.disk} GB, "
        f"auto-rent {'on' if args.auto_rent else 'off'}")
    try:
        while True:
            if poll(st, args, time.time()):
                log("rented: watch ends, no more alerts")
                break
            if args.once or time.time() >= end:
                break
            time.sleep(POLL_S - time.time() % POLL_S)  # next whole half-minute
    except KeyboardInterrupt:
        log("stopped by you (Ctrl-C)")
        return 0
    except Exception as e:
        notify("Deal watcher stopped", f"{type(e).__name__}: {e}")
        raise
    log("time is up")
    return 0


if __name__ == "__main__":
    sys.exit(main())
