"""JSON file-backed run & scenario store and timeseries builder."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from voltfleet.sim.scenario import Scenario


class RunStore:
    """Stores generated scenarios and completed simulation runs as JSON files."""

    def __init__(self, base_dir: Path = Path("runs/api"), max_runs: int = 200) -> None:
        self.base_dir = base_dir
        self.scenarios_dir = base_dir / "scenarios"
        self.runs_dir = base_dir / "runs"
        self.scenarios_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.max_runs = max_runs

    def save_scenario(self, scen: Scenario) -> str:
        sid = f"scen_{scen.seed}_{uuid.uuid4().hex[:6]}"
        scen.save_json(self.scenarios_dir / f"{sid}.json")
        return sid

    def load_scenario(self, sid: str) -> Optional[Scenario]:
        p = self.scenarios_dir / f"{sid}.json"
        if not p.exists():
            return None
        return Scenario.load_json(p)

    def save_run(self, run_data: Dict[str, Any]) -> str:
        rid = run_data["run_id"]
        p = self.runs_dir / f"{rid}.json"
        with p.open("w", encoding="utf-8") as f:
            json.dump(run_data, f)
        self._enforce_limit()
        return rid

    def load_run(self, rid: str) -> Optional[Dict[str, Any]]:
        p = self.runs_dir / f"{rid}.json"
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _enforce_limit(self) -> None:
        files = sorted(self.runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        while len(files) > self.max_runs:
            oldest = files.pop(0)
            oldest.unlink(missing_ok=True)


def build_timeseries(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Derive per-van SoC over time, per-charger load, and energy per van from event log."""
    van_soc: Dict[str, List[Dict[str, float]]] = {}
    van_energy: Dict[str, float] = {}
    charger_load: Dict[str, List[Dict[str, float]]] = {}

    for ev in events:
        t = float(ev["t"])
        vid = ev.get("van")
        cid = ev.get("charger")
        etype = ev.get("type")
        if vid and ev.get("soc") is not None:
            van_soc.setdefault(vid, []).append({"t": t, "soc": float(ev["soc"])})
        if vid and etype in ("depart", "forced_charge"):
            van_energy[vid] = round(van_energy.get(vid, 0.0) + float(ev.get("kwh", 0.0)), 4)
        if cid and etype == "charge_start":
            charger_load.setdefault(cid, []).append({"t": t, "kwh": float(ev.get("kwh", 0.0))})

    return {
        "van_soc": van_soc,
        "van_energy_kwh": van_energy,
        "charger_load": charger_load,
    }


def derive_driver_state(events: List[Dict[str, Any]], van_id: str, t: float) -> Dict[str, Any]:
    """Derive a van's current and next action at minute t from the event log."""
    past = [ev for ev in events if ev.get("van") == van_id and float(ev["t"]) <= t]
    future = [ev for ev in events if ev.get("van") == van_id and float(ev["t"]) > t]
    current = past[-1] if past else None
    nxt = future[0] if future else None
    return {
        "van_id": van_id,
        "t": t,
        "current_event": current,
        "next_event": nxt,
        "soc": current.get("soc") if current else None,
    }
