"""Metrics for go-around arrows. Learning step 7.3.

Inputs are the per-frame records from pipeline.frame_record (what was shown
on each frame, in time order) and, for lead time and false alarms, events
labeled by hand: moments when something was actually in the skier's way.

Label file format (data/labels/hazard_events/<video name>.json):
    [{"time_s": 12.4, "kind": "static", "open_side": "left"}, ...]
time_s is when the skier reached (or passed) the hazard; open_side is optional.
"""

from __future__ import annotations

import numpy as np

USEFUL_LEAD_S = 6.0  # A warning earlier than this before an event is not counted as being about it
LATE_GRACE_S = 0.5  # Warnings shown up to this long after the event still belong to it


def _warning(record) -> bool:
    """Whether the frame showed an arrow or a slow-down warning."""
    return record.get("detour_side") is not None or bool(record.get("blocked"))


def warning_episodes(records: list) -> list:
    """Group consecutive warning frames into episodes: [(start time, end time, sides shown)]."""
    episodes, current = [], None
    for record in records:
        if _warning(record):
            if current is None:
                current = [record["time_s"], record["time_s"], set()]
            current[1] = record["time_s"]
            current[2].add(record.get("detour_side") or "blocked")
        elif current is not None:
            episodes.append(tuple(current))
            current = None
    if current is not None:
        episodes.append(tuple(current))
    return episodes


def warning_lead_time(records: list, labeled_events: list) -> list:
    """Seconds of warning before each labeled event (0 = missed), plus whether the side was right.

    Returns [{"time_s", "lead_s", "side_correct"}]. For each event, the
    warning is the first warning frame in the USEFUL_LEAD_S before it, and the
    lead time is how long before the event it appeared. side_correct is None
    when the event has no open_side label or no arrow was shown.
    Report the median lead time and how many events were missed.
    """
    results = []
    for event in labeled_events:
        t = float(event["time_s"])
        window = [r for r in records if t - USEFUL_LEAD_S <= r["time_s"] <= t and _warning(r)]
        lead = t - window[0]["time_s"] if window else 0.0
        shown = [r["detour_side"] for r in window if r.get("detour_side")]
        correct = None
        if event.get("open_side") and shown:
            # The side shown last before the event is the one the skier would have followed.
            correct = shown[-1] == event["open_side"]
        results.append({"time_s": t, "lead_s": lead, "side_correct": correct})
    return results


def false_alarm_rate(records: list, labeled_events: list) -> float:
    """Share of warning episodes that match no labeled hazard (nan when nothing was shown)."""
    episodes = warning_episodes(records)
    if not episodes:
        return float("nan")
    times = [float(e["time_s"]) for e in labeled_events]
    false = sum(
        1 for start, end, _ in episodes
        if not any(start - LATE_GRACE_S <= t <= end + USEFUL_LEAD_S for t in times)
    )
    return false / len(episodes)


def detour_clearance(records: list, skier_trajectories: list) -> dict:
    """Closest approach of the drawn arrows to obstacles and to other skiers' actual positions.

    skier_trajectories: [(shot id, GroundTrajectory)] in the same ground frame
    as the arrows (from scripts/build_trajectories.py). Each arrow point is
    compared with where every skier really was at the time the filming skier
    would reach that point, so a predicted route that was wrong shows up here.
    An arrow that leads into a skier is a failure.

    Returns {"static_m": smallest obstacle distance, "skier_m": smallest skier
    distance}; None for either when there is nothing to measure.
    """
    static = [r["arrow_static_clearance_m"] for r in records if r.get("arrow_static_clearance_m") is not None]
    skier = []
    for record in records:
        if record.get("detour_xy_m") is None or record.get("detour_times_s") is None:
            continue
        points, times = np.array(record["detour_xy_m"]), np.array(record["detour_times_s"])
        for shot, trajectory in skier_trajectories:
            if shot != record["shot"]:
                continue
            # Only arrow points whose time falls inside the trajectory: no extrapolation.
            inside = (times >= trajectory.times_s[0]) & (times <= trajectory.times_s[-1])
            if not inside.any():
                continue
            actual = np.stack([np.interp(times[inside], trajectory.times_s, trajectory.xy_m[:, k]) for k in (0, 1)], 1)
            skier.append(float(np.linalg.norm(points[inside] - actual, axis=1).min()))
    return {"static_m": min(static) if static else None, "skier_m": min(skier) if skier else None}


def side_flip_rate(records: list) -> float:
    """Left-right switches per minute of arrows shown for the same hazard; lower is steadier."""
    flips, shown = 0, 0.0
    for a, b in zip(records, records[1:]):
        if a.get("detour_side") and b.get("detour_side"):
            shown += b["time_s"] - a["time_s"]
            if _same_hazard(a, b) and a["detour_side"] != b["detour_side"]:
                flips += 1
    return flips / (shown / 60.0) if shown > 0 else float("nan")


def _same_hazard(a, b) -> bool:
    """Whether two records' arrows avoid the same hazard (same skier, or a static one within 3 m)."""
    if not a["hazards"] or not b["hazards"] or a["shot"] != b["shot"]:
        return False
    ha, hb = a["hazards"][0], b["hazards"][0]
    if ha["kind"] != hb["kind"]:
        return False
    if ha["kind"] == "skier":
        return ha["track_id"] == hb["track_id"]
    return float(np.linalg.norm(np.subtract(ha["xy_m"], hb["xy_m"]))) < 3.0
