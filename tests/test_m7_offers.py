import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("offers", Path(__file__).parents[1] / "scripts" / "m7" / "offers.py")
offers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(offers)

# South Africa m:149491 as vast.ai's API returned it on 2026-11-22 (UI price: $0.861/h with a 181 GB disk)
ZA = {"compute_cap": 890, "gpu_ram": 49140, "cuda_max_good": 13.4, "cpu_cores_effective": 32.0, "cpu_ram": 128977,
      "disk_space": 935.07, "disk_bw": 16998.4, "inet_down": 2216.7, "reliability2": 0.99776, "verification": "verified",
      "duration": 2395121, "dph_total": 0.80269, "storage_cost": 0.24204, "inet_down_cost": 0.04, "inet_up_cost": 0.04}


def test_listing_that_meets_everything_passes():
    assert offers.failures(ZA) == []


def test_each_shortfall_is_named():
    bad = {**ZA, "cuda_max_good": 12.8, "cpu_cores_effective": 8.0, "verification": "unverified"}
    assert offers.failures(bad) == ["max CUDA ≥ 13.0 (driver ≥ 580)", "≥ 12 usable vCPU", "verified"]
    assert "compute capability 8.9 (L40S)" in offers.failures({k: v for k, v in ZA.items() if k != "compute_cap"})


def test_twelve_usable_vcpu_pass():
    # R7 measured ≈ 2.5 cores busy at peak under C 48 (plan 52): 12 is enough
    assert offers.failures({**ZA, "cpu_cores_effective": 12.0}) == []


def test_hourly_matches_the_ui_and_total_adds_bandwidth():
    assert abs(offers.hourly(ZA, 181) - 0.861) < 0.005   # the UI's price includes the disk you pick
    t = offers.total(ZA, hours=25, setups=4, disk=200)
    assert abs(t - (offers.hourly(ZA, 200) * 25 + 4 * 31 * 0.04 + 4 * 3 * 0.04)) < 1e-9


def test_disk_requirement_follows_the_disk_you_rent(monkeypatch):
    small = {**ZA, "disk_space": 130}
    monkeypatch.setattr(offers, "MIN_DISK", 120)    # e.g. --phase 3
    assert not any("disk you rent" in f for f in offers.failures(small))
    monkeypatch.setattr(offers, "MIN_DISK", 150)    # --phase 2 or 4
    assert any("disk you rent" in f for f in offers.failures(small))


def test_known_bad_machine_fails():
    assert any("known bad" in f for f in offers.failures({**ZA, "machine_id": 149957}))


def test_ssh_broken_machine_is_never_a_deal():   # F76: Quebec m:154935 refused SSH on two fresh boxes
    assert any("known bad" in f for f in offers.failures({**ZA, "machine_id": 154935}))


def test_r8_and_r9_need_three_days(monkeypatch):
    two_days = {**ZA, "duration": 2 * 86400}
    monkeypatch.setattr(offers, "MIN_DAYS", offers.MIN_DAYS_BY_PHASE.get(7, 1))   # R7: a day is enough
    assert not any("max duration" in f for f in offers.failures(two_days))
    for phase in (8, 9):
        monkeypatch.setattr(offers, "MIN_DAYS", offers.MIN_DAYS_BY_PHASE[phase])
        assert any("max duration" in f for f in offers.failures(two_days))


def test_slow_internet_machine_is_never_a_deal():   # F80: Türkiye m:24733 fetched PyPI wheels at 0.4-1.9 MB/s
    assert any("slow internet" in f for f in offers.failures({**ZA, "machine_id": 24733}))


def test_phase12_minimums():
    """R12 (plan 55): 180 GB disk (base + merged + AWQ + TIES + 3 venvs), a listing that lives >= 1.5 days (fuse 15 h)."""
    assert offers.PHASES[12] == (180, 10) and offers.MIN_DAYS_BY_PHASE[12] == 1.5


def test_phase13_minimums():
    """R13 (plan 57): no AWQ / TIES, so 150 GB; EST_H 4 h (2.2-3.4 h) -> fuse 6 h inside a >= 0.5-day listing."""
    assert offers.PHASES[13] == (150, 4) and offers.MIN_DAYS_BY_PHASE[13] == 0.5
