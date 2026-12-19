"""Human-in-the-loop preference capture and severity-weighted KL-anchored adaptation for MaskablePPO.

Note on learning architecture:
  - Main learning is trial-and-error RL (MaskablePPO rollouts in FleetEnv via scripts/train.py).
  - Human feedback is a lightweight production adaptation layer that weights minor sequencing/order
    edits (e.g. V01: charge->work changed to work->charge) lower than major wrong-vehicle edits,
    and anchors updates with a KL penalty to preserve the core trial-and-error RL policy.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch


FEEDBACK_FILE = Path("runs/human_feedback/feedback.jsonl")
MINOR_EDIT_WEIGHT = 0.35
MAJOR_EDIT_WEIGHT = 1.0


def record_human_override_sample(
    obs: np.ndarray,
    mask: np.ndarray,
    chosen_action: int,
    job_id: str,
    van_id: str,
    feedback_path: Path = FEEDBACK_FILE,
    *,
    decision_type: str = "job",
    target_id: Optional[str] = None,
    ai_action: Optional[int] = None,
    mistake_severity: str = "major",
    edit_type: str = "vehicle_reassignment",
    weight: Optional[float] = None,
) -> bool:
    """Append a valid masked owner override (obs, mask, action) sample for production PPO adaptation.

    Minor sequencing tweaks (e.g., swapping charge->work to work->charge on the same vehicle)
    default to MINOR_EDIT_WEIGHT (0.35), whereas mischoosing a vehicle defaults to MAJOR_EDIT_WEIGHT (1.0).
    """
    act_int = int(chosen_action)
    if act_int < 0 or act_int >= len(mask) or not bool(mask[act_int]):
        return False

    severity = "minor" if mistake_severity == "minor" else "major"
    sample_weight = (
        float(weight)
        if weight is not None
        else (MINOR_EDIT_WEIGHT if severity == "minor" else MAJOR_EDIT_WEIGHT)
    )

    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now().isoformat(),
        "job_id": job_id,
        "target_id": target_id or job_id,
        "decision_type": decision_type,
        "van_id": van_id,
        "action": act_int,
        "ai_action": int(ai_action) if ai_action is not None else None,
        "mistake_severity": severity,
        "edit_type": edit_type,
        "weight": round(sample_weight, 4),
        "obs": [round(float(x), 6) for x in obs.tolist()],
        "mask": [bool(m) for m in mask.tolist()],
    }
    with feedback_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return True


def load_feedback_samples(feedback_path: Path = FEEDBACK_FILE) -> List[Dict[str, Any]]:
    if not feedback_path.exists():
        return []
    samples: List[Dict[str, Any]] = []
    with feedback_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def summarize_feedback_samples(feedback_path: Path = FEEDBACK_FILE) -> Dict[str, Any]:
    """Return counts (minor vs major) and compact recent audit entries."""
    samples = load_feedback_samples(feedback_path)
    minor_count = sum(1 for s in samples if s.get("mistake_severity") == "minor")
    major_count = len(samples) - minor_count
    recent = [
        {
            "timestamp": s.get("timestamp"),
            "van_id": s.get("van_id"),
            "decision_type": s.get("decision_type", "job"),
            "target_id": s.get("target_id") or s.get("job_id"),
            "action": s.get("action"),
            "ai_action": s.get("ai_action"),
            "mistake_severity": s.get("mistake_severity", "major"),
            "edit_type": s.get("edit_type", "vehicle_reassignment"),
            "weight": s.get("weight", MAJOR_EDIT_WEIGHT),
        }
        for s in samples[-10:]
    ]
    return {
        "num_samples": len(samples),
        "minor_count": minor_count,
        "major_count": major_count,
        "recent": recent,
    }


def adapt_ppo_from_feedback(
    ppo_planner: Any,
    feedback_path: Path = FEEDBACK_FILE,
    out_dir: Path = Path("runs/ppo_human_adapted"),
    epochs: int = 12,
    lr: float = 1e-4,
    kl_coef: float = 0.25,
) -> Dict[str, Any]:
    """Fine-tune MaskablePPO policy logits on owner edits with severity weighting and KL anchoring.

    - Minor edits (same-van sequence tweaks like charge->work -> work->charge) use lower weight (0.35).
    - Major edits (wrong-vehicle selection) use full weight (1.0).
    - A KL(ref || current) term preserves the main trial-and-error RL policy during production updates.
    """
    raw_samples = load_feedback_samples(feedback_path)
    samples = [
        s
        for s in raw_samples
        if 0 <= int(s["action"]) < len(s["mask"]) and bool(s["mask"][int(s["action"])])
    ]
    if not samples:
        return {
            "adapted": False,
            "num_samples": 0,
            "minor_samples": 0,
            "major_samples": 0,
            "message": "No valid human override samples recorded yet.",
        }

    obs_arr = np.asarray([s["obs"] for s in samples], dtype=np.float32)
    mask_arr = np.asarray([s["mask"] for s in samples], dtype=bool)
    act_arr = np.asarray([s["action"] for s in samples], dtype=np.int64)
    weights_arr = np.asarray(
        [
            float(
                s.get(
                    "weight",
                    MINOR_EDIT_WEIGHT if s.get("mistake_severity") == "minor" else MAJOR_EDIT_WEIGHT,
                )
            )
            for s in samples
        ],
        dtype=np.float32,
    )

    minor_samples = sum(1 for s in samples if s.get("mistake_severity") == "minor")
    major_samples = len(samples) - minor_samples

    if getattr(ppo_planner, "obs_rms", None) is not None:
        rms = ppo_planner.obs_rms
        clip = float(getattr(ppo_planner, "clip_obs", 10.0))
        obs_arr = np.clip((obs_arr - rms.mean) / np.sqrt(rms.var + 1e-8), -clip, clip).astype(np.float32)

    policy = ppo_planner.model.policy
    obs_t = torch.as_tensor(obs_arr, dtype=torch.float32)
    mask_t = torch.as_tensor(mask_arr, dtype=torch.bool)
    act_t = torch.as_tensor(act_arr, dtype=torch.long)
    weights_t = torch.as_tensor(weights_arr, dtype=torch.float32)
    valid_f = mask_t.float()

    # Freeze reference distribution from the trial-and-error RL policy before human-feedback update
    policy.eval()
    with torch.no_grad():
        ref_dist = policy.get_distribution(obs_t, action_masks=mask_t)
        ref_probs = ref_dist.distribution.probs.detach().clamp(min=1e-8)
        ref_log_probs = torch.log(ref_probs)

    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    initial_loss = None
    final_loss = None
    final_kl = 0.0

    for ep in range(epochs):
        optimizer.zero_grad()
        dist = policy.get_distribution(obs_t, action_masks=mask_t)
        log_probs = dist.log_prob(act_t)
        bc_loss = -(weights_t * log_probs).mean()

        curr_probs = dist.distribution.probs.clamp(min=1e-8)
        curr_log_probs = torch.log(curr_probs)
        kl_div = (valid_f * ref_probs * (ref_log_probs - curr_log_probs)).sum(dim=-1).mean()

        entropy = dist.entropy().mean()
        loss = bc_loss + kl_coef * kl_div - 0.01 * entropy
        if ep == 0:
            initial_loss = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        optimizer.step()
        final_loss = float(loss.item())
        final_kl = float(kl_div.item())

    policy.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out = out_dir / "best_model.zip"
    ppo_planner.model.save(model_out)

    vec_out = out_dir / "best_vecnormalize.pkl"
    if getattr(ppo_planner, "obs_rms", None) is not None:
        copied = False
        src_vec = getattr(ppo_planner, "vecnorm_path", None)
        if src_vec is not None and Path(src_vec).exists() and Path(src_vec).resolve() != vec_out.resolve():
            shutil.copy2(src_vec, vec_out)
            copied = True
        if not copied:
            src_candidates = sorted(
                Path("runs").glob("*/best_vecnormalize.pkl"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for src in src_candidates:
                if src.parent.resolve() != out_dir.resolve():
                    shutil.copy2(src, vec_out)
                    copied = True
                    break
        if copied and hasattr(ppo_planner, "vecnorm_path"):
            ppo_planner.vecnorm_path = vec_out
    if hasattr(ppo_planner, "model_path"):
        ppo_planner.model_path = model_out

    return {
        "adapted": True,
        "learning_mode": "production_human_feedback_kl_anchored",
        "num_samples": len(samples),
        "minor_samples": minor_samples,
        "major_samples": major_samples,
        "epochs": epochs,
        "kl_coef": kl_coef,
        "initial_loss": round(float(initial_loss), 4),
        "final_loss": round(float(final_loss), 4),
        "final_kl": round(float(final_kl), 5),
        "saved_model": str(model_out),
    }
