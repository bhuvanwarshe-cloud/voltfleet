"""Pydantic v2 request and response schemas for the VoltFleet AI & Simulation API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    model_path: Optional[str] = None
    geo_mode: str
    approximate_geography: bool = True
    energy_mode: str = "physics_v2"
    traffic_source: str = "uncalibrated_assumption"
    simulated_data: bool = True


class ScenarioRequest(BaseModel):
    seed: int = 42
    num_vans: Optional[int] = Field(default=None, ge=3, le=15)
    num_jobs: Optional[int] = Field(default=None, ge=1, le=200)
    num_chargers: Optional[int] = Field(default=None, ge=1, le=9)
    disruptions: bool = True


class ScenarioResponse(BaseModel):
    scenario_id: str
    seed: int
    num_vans: int
    num_jobs: int
    num_chargers: int
    num_disruptions: int
    metadata: Dict[str, Any]


class RunRequest(BaseModel):
    scenario_id: Optional[str] = None
    seed: Optional[int] = None
    num_vans: Optional[int] = Field(default=None, ge=3, le=15)
    num_jobs: Optional[int] = Field(default=None, ge=1, le=200)
    policy: Literal["ppo", "rolling_horizon", "nearest", "heuristic", "random"] = "ppo"
    allow_fallback: bool = False


class RunResponse(BaseModel):
    run_id: str
    policy: str
    seed: int
    geo_mode: str = "fallback"
    approximate_geography: bool = True
    fallback_mode: bool = False
    inference_ms_mean: float
    kpis: Dict[str, float]
    events: List[Dict[str, Any]]


class CompareRequest(BaseModel):
    scenario_id: Optional[str] = None
    seed: int = 42
    num_vans: Optional[int] = Field(default=None, ge=3, le=15)
    num_jobs: Optional[int] = Field(default=None, ge=1, le=200)


class SessionCreateRequest(BaseModel):
    seed: int = 42
    num_vans: Optional[int] = Field(default=None, ge=3, le=15)
    num_jobs: Optional[int] = Field(default=None, ge=1, le=200)
    policy: Literal["ppo", "rolling_horizon", "nearest", "heuristic", "random"] = "ppo"
    allow_fallback: bool = False


class DisruptRequest(BaseModel):
    type: Literal["breakdown", "charger_outage", "traffic", "road_closure", "urgent_job", "battery_drop"]
    van_id: Optional[str] = None
    charger_id: Optional[str] = None
    zone: Optional[int] = None
    factor: Optional[float] = 1.8
    duration_min: float = 45.0
    drop_node: Optional[int] = None
    weight: float = 40.0
    deadline_in_min: float = 45.0
    drop_frac: float = 0.15


class PlanProposeRequest(BaseModel):
    scenario_id: Optional[str] = None
    seed: int = 42
    num_vans: Optional[int] = Field(default=None, ge=3, le=15)
    num_jobs: Optional[int] = Field(default=None, ge=1, le=200)


class PlanStepEdit(BaseModel):
    kind: Literal["job", "charger"]
    target_id: str
    target_soc: Optional[float] = Field(default=None, gt=0.15, le=0.95)


class PlanModifyRequest(BaseModel):
    overrides: Dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of job_id -> van_id requested by the fleet manager",
    )
    sequence_overrides: Dict[str, List[PlanStepEdit]] = Field(
        default_factory=dict,
        description="Ordered per-vehicle step sequence edits (e.g. V01: [job J001, charger C1])",
    )


class PlanRejectRequest(BaseModel):
    reason: str = "Rejected by fleet manager"


class AddJobRequest(BaseModel):
    pickup_hub_idx: int = Field(default=0, ge=0, le=2)
    drop_node: Optional[int] = None
    weight_kg: float = Field(default=50.0, gt=0.0, le=1000.0)
    deadline_in_min: float = Field(default=90.0, gt=5.0, le=960.0)
    priority: Literal["normal", "urgent"] = "normal"
    divisible: bool = False


class LiveOverrideRequest(BaseModel):
    van_id: str
    job_id: Optional[str] = None
    charger_id: Optional[str] = None
    decision_type: Literal["job", "charger"] = "job"
    target_soc: Optional[float] = Field(default=None, gt=0.15, le=0.95)


class LearnFeedbackRequest(BaseModel):
    epochs: int = Field(default=12, ge=1, le=50)
    lr: float = Field(default=1e-4, gt=1e-6, le=1e-2)
    kl_coef: float = Field(default=0.25, ge=0.0, le=5.0)
