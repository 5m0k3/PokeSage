"""scripts/m7/deal_watch.py on the recorded vast.ai listing (tests/fixtures/vast_bundles_2026-12-01.json).
No network and no money: the search, rent, pause and notify calls are fakes."""
import argparse
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "m7"))
import deal_watch as dw  # noqa: E402
import offers  # noqa: E402

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "vast_bundles_2026-12-01.json").read_text())["offers"]
JAPAN = next(o for o in FIXTURE if o["machine_id"] == 39312)   # passes every M7 minimum; $0.63/h at 150 GB; traffic $0.65/TB
TAIWAN = next(o for o in FIXTURE if o["machine_id"] == 39562)  # passes the minimums; traffic $0.009/GB (over $5/TB)


def args(**kw):
    base = {"max_hourly": 1.00, "disk": 150, "auto_rent": False, "keep_running": False, "dry_run": False}
    return argparse.Namespace(**{**base, **kw})


class Fakes:
    """Records every notification and every rent/wait/pause call, in order in `events`."""
    def __init__(self, listed=(), rentals=(), rent_error=None, stop_error=None, cancel=False):
        self.listed, self.rentals = list(listed), list(rentals)
        self.rent_error, self.stop_error, self.cancel = rent_error, stop_error, cancel
        self.alerts, self.rents, self.states, self.waits, self.events = [], [], [], [], []

    def wait(self, seconds):  # stands for wait_for_pause: True = the user cancelled the pause
        self.waits.append(seconds)
        self.events.append(("wait", seconds))
        return self.cancel

    def fetch(self):
        return self.listed

    def notify(self, title, body):
        self.alerts.append(title)
        return True

    def rent(self, o, disk):
        self.rents.append(o["id"])
        if self.rent_error:
            raise self.rent_error
        return 777

    def set_state(self, iid, state):
        self.states.append((iid, state))
        self.events.append(("set", state))
        if self.stop_error:
            raise self.stop_error

    def rentals_now(self):
        return self.rentals

    def poll(self, st, a, now):
        return dw.poll(st, a, now, fetch=self.fetch, notify=self.notify, rent=self.rent, set_state=self.set_state,
                rentals=self.rentals_now, wait=self.wait)


@pytest.fixture(autouse=True)
def quiet(tmp_path, monkeypatch):
    monkeypatch.setattr(dw, "LOG", tmp_path / "deal_watch.log")
    monkeypatch.setattr(dw.subprocess, "run", lambda *a, **k: argparse.Namespace(returncode=0))  # no Mac banners from tests
    monkeypatch.setattr(dw.subprocess, "Popen", lambda *a, **k: None)  # no Mac dialogs from tests


def test_recorded_listing_passes_the_minimums_and_the_price_cap_decides():
    assert offers.failures(JAPAN) == []
    assert dw.deal(JAPAN, 150, 1.00)
    assert not dw.deal(JAPAN, 150, 0.50)


def test_traffic_must_be_under_5_dollars_per_tb_in_each_direction():
    assert not dw.deal(TAIWAN, 150, 1.00)                       # $0.009/GB = $9/TB
    assert not dw.deal({**JAPAN, "inet_up_cost": 0.005}, 150, 1.00)   # exactly $5/TB is not under it
    assert dw.deal({**JAPAN, "inet_up_cost": 0.00499}, 150, 1.00)
    assert not dw.deal({**JAPAN, "inet_down_cost": None}, 150, 1.00)  # a missing fee is not a pass


def test_storage_counts_in_the_price():
    running = offers.hourly(JAPAN, 150)
    assert running > JAPAN["dph_total"]
    assert dw.deal(JAPAN, 150, running + 0.001) and not dw.deal(JAPAN, 150, running - 0.001)


def test_alert_once_then_again_after_five_minutes_then_gone():
    f = Fakes(listed=[JAPAN])
    st = dw.State()
    f.poll(st, args(), 0)
    f.poll(st, args(), 60)     # still listed, 1 min later: no repeat
    f.poll(st, args(), 300)    # 5 min later: repeat
    f.listed = []
    f.poll(st, args(), 360)
    assert f.alerts == ["ACT NOW: L40S deal"] * 2
    assert st.seen == {}


def test_three_failed_searches_raise_one_blind_alert():
    f = Fakes()
    st = dw.State()

    def broken():
        raise OSError("timeout")
    for t in range(5):
        dw.poll(st, args(), t * 60, fetch=broken, notify=f.notify, rent=f.rent, set_state=f.set_state,
                rentals=f.rentals_now)
    assert f.alerts == ["Deal watcher blind"]
    assert st.fails == 5


def test_auto_rent_rents_the_cheapest_deal_once_and_pauses_it():
    f = Fakes(listed=[JAPAN, copy.deepcopy(JAPAN) | {"id": 999, "dph_total": 0.5}])
    st = dw.State()
    f.poll(st, args(auto_rent=True), 0)
    f.poll(st, args(auto_rent=True), 60)
    assert f.rents == [999]
    assert f.states == [(777, "stopped")]
    assert "Rented and paused" in f.alerts


def test_pause_comes_five_minutes_after_the_rent():
    f = Fakes(listed=[JAPAN])
    f.poll(dw.State(), args(auto_rent=True), 0)
    assert f.events == [("wait", 300), ("set", "stopped")]


def test_cancel_during_the_wait_keeps_the_gpu_on():
    f = Fakes(listed=[JAPAN], cancel=True)
    f.poll(dw.State(), args(auto_rent=True), 0)
    assert f.states == [] and f.alerts[-1] == "Rented, GPU running"


def test_cancel_file_is_seen_at_once_and_ignored_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(dw, "CANCEL_FILE", tmp_path / "cancel_pause")
    assert dw.wait_for_pause(0) is False
    dw.CANCEL_FILE.touch()
    assert dw.wait_for_pause(300) is True   # returns at once, no 300 s sleep


def test_cancel_file_left_from_an_older_run_does_not_cancel(tmp_path, monkeypatch):
    monkeypatch.setattr(dw, "CANCEL_FILE", tmp_path / "cancel_pause")
    monkeypatch.setattr(dw, "PAUSE_AFTER_S", 1)   # real wait: 1 s
    dw.CANCEL_FILE.touch()
    f = Fakes(listed=[JAPAN])
    dw.poll(dw.State(), args(auto_rent=True), 0, fetch=f.fetch, notify=f.notify, rent=f.rent,
            set_state=f.set_state, rentals=f.rentals_now)
    assert f.states == [(777, "stopped")]


def test_ctrl_c_during_the_wait_still_pauses_the_instance():
    f = Fakes(listed=[JAPAN])

    def interrupted(seconds):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        dw.poll(dw.State(), args(auto_rent=True), 0, fetch=f.fetch, notify=f.notify, rent=f.rent,
                set_state=f.set_state, rentals=f.rentals_now, wait=interrupted)
    assert f.states == [(777, "stopped")]


def test_a_rent_ends_the_watch_and_a_failed_rent_does_not():
    f = Fakes(listed=[JAPAN])
    assert f.poll(dw.State(), args(auto_rent=True), 0) is True
    f = Fakes(listed=[JAPAN], rent_error=OSError("HTTP Error 500"))
    assert f.poll(dw.State(), args(auto_rent=True), 0) is False
    f = Fakes(listed=[JAPAN], stop_error=OSError("HTTP Error 500"))
    assert f.poll(dw.State(), args(auto_rent=True), 0) is True   # rented, even if not paused: still ends


def test_keep_running_skips_the_pause():
    f = Fakes(listed=[JAPAN])
    f.poll(dw.State(), args(auto_rent=True, keep_running=True), 0)
    assert f.rents == [JAPAN["id"]] and f.states == []


def test_existing_deal_watch_instance_blocks_a_rent():
    f = Fakes(listed=[JAPAN], rentals=[{"id": 5, "label": "deal-watch"}])
    f.poll(dw.State(), args(auto_rent=True), 0)
    assert f.rents == [] and "Rent failed" in f.alerts


def test_failed_rent_is_not_retried_in_the_same_run():
    f = Fakes(listed=[JAPAN], rent_error=OSError("HTTP Error 500"))
    st = dw.State()
    f.poll(st, args(auto_rent=True), 0)
    f.poll(st, args(auto_rent=True), 60)
    assert f.rents == [JAPAN["id"]] and f.alerts.count("Rent failed") == 1


def test_failed_pause_says_the_gpu_is_billing():
    f = Fakes(listed=[JAPAN], stop_error=OSError("HTTP Error 500"))
    f.poll(dw.State(), args(auto_rent=True), 0)
    assert "Rented, NOT paused" in f.alerts and "NOT paused" in dw.LOG.read_text()


def test_dry_run_rents_nothing():
    f = Fakes(listed=[JAPAN])
    f.poll(dw.State(), args(auto_rent=True, dry_run=True), 0)
    assert f.rents == [] and f.states == []


def test_ntfy_failure_is_logged_without_the_topic(tmp_path, monkeypatch):
    topic_file = tmp_path / "ntfy_topic"
    topic_file.write_text("secret-topic-name")
    monkeypatch.setattr(dw, "TOPIC_FILE", topic_file)

    def down(*a, **k):
        raise OSError("ntfy.sh/secret-topic-name unreachable")
    monkeypatch.setattr(dw.urllib.request, "urlopen", down)
    assert dw.notify("ACT NOW", "test") is False
    log = dw.LOG.read_text()
    assert "notify: ntfy failed (OSError)" in log and "secret-topic-name" not in log


def test_mac_alert_is_a_banner_and_a_spoken_title(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(dw, "TOPIC_FILE", Path("/nonexistent/ntfy_topic"))  # skip the phone part
    monkeypatch.setattr(dw.subprocess, "run", lambda cmd, **k: calls.append(cmd[0]) or argparse.Namespace(returncode=1))
    dw.notify("ACT NOW", "test")
    assert calls == ["osascript", "say"]
    assert "banner failed (osascript exit 1)" in dw.LOG.read_text()


def test_mac_alert_opens_a_dialog_that_waits_for_ok(monkeypatch):
    dialogs = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(dw, "TOPIC_FILE", Path("/nonexistent/ntfy_topic"))  # skip the phone part
    monkeypatch.setattr(dw.subprocess, "run", lambda cmd, **k: argparse.Namespace(returncode=0))
    monkeypatch.setattr(dw.subprocess, "Popen", lambda cmd, **k: dialogs.append(cmd))
    dw.notify("ACT NOW", "test")
    assert dialogs[0][:2] == ["osascript", "-e"] and "display dialog" in dialogs[0][2]
    assert "giving up" not in dialogs[0][2]   # no timeout: it stays until OK


def test_keep_running_needs_auto_rent(capsys):
    with pytest.raises(SystemExit):
        dw.main(["--keep-running", "--once"])



def test_phase_sets_disk_and_duration(monkeypatch):
    monkeypatch.setattr(offers, "MIN_DAYS", 1)
    a = dw.build_parser().parse_args(["--phase", "8", "--once"])
    dw.apply_phase(a)
    assert a.disk == 180 and offers.MIN_DAYS == 3
    assert not dw.deal({**JAPAN, "duration": 2 * 86400, "disk_space": 400}, a.disk, 1.0)   # 2 days < R8's 3


def test_rent_body_pins_the_cuda_13_image(monkeypatch):
    # R8 (2026-12-02): the untagged image came up with CUDA toolkit 12.1, which setup.sh refuses (F59)
    sent = []
    monkeypatch.setattr(dw, "vast", lambda method, path, body=None: sent.append(body) or {"new_contract": 7})
    assert dw.rent({"id": 1}, 180) == 7
    assert sent[0]["image"] == "vastai/pytorch:cuda-13.2.1-auto"
