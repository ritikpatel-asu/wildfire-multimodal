"""Simulated real-time streaming mode: replays historical evidence arrivals in chronological
order, at a configurable speed, demonstrating how the system would behave on a live feed without
requiring any paid/unreliable live API (project spec section 18).

Every timestamp replayed here is either REAL (FIRMS detection times) or SYNTHETIC (post
created_at, itself grounded near a real event time by src/etl/build_demo_events.py) -- the replay
mechanism itself is what's SIMULATED, not the underlying timestamps.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT


@dataclass
class StreamArrival:
    timestamp: pd.Timestamp
    event_id: str
    kind: str  # "satellite_detection" | "text_post"
    detail: str
    provenance: str


def build_arrival_log(events: pd.DataFrame, posts: pd.DataFrame) -> list[StreamArrival]:
    """Merge event-start "satellite detection" arrivals and post "text post" arrivals into one
    chronologically sorted log."""
    arrivals: list[StreamArrival] = []

    for _, ev in events.iterrows():
        arrivals.append(
            StreamArrival(
                timestamp=pd.Timestamp(ev["event_start"]),
                event_id=ev["event_id"],
                kind="satellite_detection",
                detail=(
                    f"FIRMS detection cluster near {ev.get('linked_place', ev['region'])} "
                    f"({ev['n_detections']} pixels)"
                ),
                provenance=ev["provenance"],
            )
        )

    for _, post in posts.iterrows():
        arrivals.append(
            StreamArrival(
                timestamp=pd.Timestamp(post["created_at"]),
                event_id=post["event_id"],
                kind="text_post",
                detail=post["text"],
                provenance=post["provenance"],
            )
        )

    arrivals.sort(key=lambda a: a.timestamp)
    return arrivals


def replay(
    arrivals: list[StreamArrival], speed_multiplier: float = 3600.0, max_events: int | None = None
) -> Iterator[StreamArrival]:
    """Yield arrivals in order, sleeping for (real gap / speed_multiplier) between each.

    speed_multiplier=3600 means 1 real hour of history plays back in 1 second -- a full 90-day
    history replays in a few dozen seconds. Set to a very large number (or use the CLI's
    --instant flag) to disable sleeping entirely for fast demos/tests.
    """
    prev_ts: pd.Timestamp | None = None
    count = 0
    for arrival in arrivals:
        if max_events is not None and count >= max_events:
            return
        if prev_ts is not None and speed_multiplier > 0:
            gap_seconds = (arrival.timestamp - prev_ts).total_seconds()
            sleep_for = max(0.0, gap_seconds / speed_multiplier)
            time.sleep(min(sleep_for, 5.0))  # cap any single wait so a demo never stalls too long
        prev_ts = arrival.timestamp
        count += 1
        yield arrival


def main(speed: float = 3600.0, max_events: int = 200, instant: bool = False) -> None:
    events = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "fusion_events.parquet")
    posts = pd.read_parquet(PROJECT_ROOT / "data" / "interim" / "demo_event_posts_featured.parquet")

    arrivals = build_arrival_log(events, posts)
    print(f"loaded {len(arrivals)} chronological arrivals from {arrivals[0].timestamp} to {arrivals[-1].timestamp}")

    effective_speed = 0 if instant else speed
    for arrival in replay(arrivals, speed_multiplier=effective_speed, max_events=max_events):
        tag = "SATELLITE" if arrival.kind == "satellite_detection" else "TEXT_POST"
        print(f"[{arrival.timestamp}] {tag:>9} ({arrival.provenance}) event={arrival.event_id}: {arrival.detail[:80]}")


if __name__ == "__main__":
    import typer

    typer.run(main)
