"""Temporal compatibility scoring.

Lives alongside distance.py (rather than in its own top-level package) because fusion consumes
spatial and temporal compatibility identically -- both are [0, 1] decay scores derived from a
raw physical distance (km vs hours) between a piece of corroborating evidence and the event.
See docs/architecture.md.
"""

from __future__ import annotations

from src.config import load_config


def temporal_compatibility(delta_hours: float | None) -> float:
    """Convert a signed time difference (evidence_time - event_time, in hours) into a [0, 1] score.

    Uses exponential half-life decay: compatibility = 0.5 ** (|delta_hours| / half_life_hours).
    Evidence posted strictly before the event (with more than a short grace period, to allow for
    early smoke sightings preceding official detection) is further discounted by
    `pre_event_penalty`, since a post cannot corroborate a fire that hasn't started yet -- an
    early report is plausible, but should count for less than a same-time or after-the-fact one.
    """
    if delta_hours is None:
        return 0.0

    cfg = load_config("temporal")["temporal_compatibility"]
    half_life = cfg["half_life_hours"]
    max_hours = cfg["max_considered_hours"]
    grace = cfg["pre_event_grace_hours"]
    penalty = cfg["pre_event_penalty"]

    abs_delta = abs(delta_hours)
    if abs_delta > max_hours:
        return 0.0

    score = 0.5 ** (abs_delta / half_life)

    if delta_hours < -grace:
        score *= penalty

    return max(0.0, min(1.0, score))


def hours_between(t1, t2) -> float:
    """Signed hours between two datetimes: (t1 - t2) in hours."""
    return (t1 - t2).total_seconds() / 3600.0
