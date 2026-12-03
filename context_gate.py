"""
context_gate.py — Pure Timestamp + Laya Temporal Context Gate

Zero hardcoded phrase/greeting/recall regexes.
Uses real elapsed timestamps (IST) + a single CPU Laya typed-decision call
(zero NPU contention) to decide:
  1. Present conversation burst boundary (persisted per session so Turn 2+
     never resurrects stale turns dropped on Turn 1).
  2. Memory scope: present_only | recall_past_chat | personal_archive | saved_links.
  3. A concise, non-bossy [Time: ...] factual anchor for the model.
"""

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from laya_engine import decide_temporal_memory_scope
from time_utils import (
    LOCAL_TZ,
    get_current_time,
    get_time_bucket,
    human_gap,
    parse_timestamp_safe,
)

# All temporal thresholds are env-configurable (seconds)
MIN_FRESH_GAP_SEC = float(os.getenv("BOTBOT_MIN_FRESH_GAP_SEC", str(15 * 60)))             # <15m = same active exchange
BUCKET_SHIFT_GAP_SEC = float(os.getenv("BOTBOT_BUCKET_SHIFT_GAP_SEC", str(45 * 60)))       # time-of-day shift after 45m
INTERNAL_BURST_GAP_SEC = float(os.getenv("BOTBOT_INTERNAL_BURST_GAP_SEC", str(90 * 60)))   # internal break inside DB history
HARD_BURST_BREAK_SEC = float(os.getenv("BOTBOT_HARD_BURST_BREAK_SEC", str(150 * 60)))      # >=2.5h = fresh conversation
EXPLICIT_RECALL_WINDOW_SEC = float(os.getenv("BOTBOT_RECALL_WINDOW_SEC", str(6 * 3600)))   # widen history on recall
ROLLING_SUMMARY_MAX_AGE_SEC = float(os.getenv("BOTBOT_ROLLING_MAX_AGE_SEC", str(90 * 60)))
RECALL_SUMMARY_MAX_AGE_SEC = float(os.getenv("BOTBOT_RECALL_SUMMARY_AGE_SEC", str(24 * 3600)))

# Remembers the active burst start timestamp per session so Turn 2+ stays anchored cleanly
_SESSION_BURST_FLOOR: Dict[str, float] = {}


def _local_bucket(ts_val: Any) -> Optional[str]:
    dt = parse_timestamp_safe(ts_val)
    if dt is None:
        return None
    return get_time_bucket(dt.astimezone(LOCAL_TZ).hour)


def reset_session_burst_floor(session_id: str) -> None:
    _SESSION_BURST_FLOOR.pop(session_id, None)


def slice_present_conversation(
    turns: List[Dict[str, Any]],
    now: Optional[datetime] = None,
    session_id: Optional[str] = None,
    explicit_recall: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Pure timestamp + session-floor history slicing (zero phrase regexes)."""
    cur_dt = get_current_time(now)
    cur_utc = cur_dt.astimezone(timezone.utc)
    cur_bucket = get_time_bucket(cur_dt.hour)

    if not turns:
        return [], {
            "is_fresh_burst": True,
            "reason": "no_prior_turns",
            "gap_from_last_sec": None,
            "cur_bucket": cur_bucket,
            "prev_bucket": None,
            "dropped_stale_turns": 0,
        }

    # Respect the active session burst floor unless the user is recalling older chat
    floor_ts = None if explicit_recall else (_SESSION_BURST_FLOOR.get(session_id) if session_id else None)
    scoped = turns
    dropped_by_floor = 0
    if floor_ts is not None:
        kept = []
        for t in turns:
            ts = parse_timestamp_safe(t.get("timestamp"))
            if ts is None or ts.timestamp() >= floor_ts:
                kept.append(t)
            else:
                dropped_by_floor += 1
        scoped = kept

    if not scoped:
        last_orig = parse_timestamp_safe(turns[-1].get("timestamp"))
        gap_orig = max(0.0, (cur_utc - last_orig).total_seconds()) if last_orig else 0.0
        return [], {
            "is_fresh_burst": True,
            "reason": "session_burst_floor",
            "gap_from_last_sec": round(gap_orig, 1),
            "cur_bucket": cur_bucket,
            "prev_bucket": _local_bucket(turns[-1].get("timestamp")),
            "dropped_stale_turns": len(turns),
        }

    last_ts = parse_timestamp_safe(scoped[-1].get("timestamp"))
    prev_bucket = _local_bucket(scoped[-1].get("timestamp"))
    gap_from_last = max(0.0, (cur_utc - last_ts).total_seconds()) if last_ts else 0.0

    if not explicit_recall and gap_from_last >= HARD_BURST_BREAK_SEC:
        return [], {
            "is_fresh_burst": True,
            "reason": f"gap>={int(HARD_BURST_BREAK_SEC // 60)}m",
            "gap_from_last_sec": round(gap_from_last, 1),
            "cur_bucket": cur_bucket,
            "prev_bucket": prev_bucket,
            "dropped_stale_turns": len(turns),
        }

    max_internal_gap = EXPLICIT_RECALL_WINDOW_SEC if explicit_recall else INTERNAL_BURST_GAP_SEC
    keep_from = 0
    for idx in range(len(scoped) - 1, 0, -1):
        t_curr = parse_timestamp_safe(scoped[idx].get("timestamp"))
        t_prev = parse_timestamp_safe(scoped[idx - 1].get("timestamp"))
        if t_curr is None or t_prev is None:
            continue
        delta = (t_curr - t_prev).total_seconds()
        b_curr = _local_bucket(scoped[idx].get("timestamp"))
        b_prev = _local_bucket(scoped[idx - 1].get("timestamp"))
        if delta >= max_internal_gap:
            keep_from = idx
            break
        if not explicit_recall and b_curr != b_prev and delta >= BUCKET_SHIFT_GAP_SEC:
            keep_from = idx
            break

    active = scoped[keep_from:]
    return active, {
        "is_fresh_burst": len(active) == 0,
        "reason": "explicit_recall_window" if explicit_recall else "active_burst",
        "gap_from_last_sec": round(gap_from_last, 1),
        "cur_bucket": cur_bucket,
        "prev_bucket": prev_bucket,
        "dropped_stale_turns": dropped_by_floor + keep_from,
    }


def decide_context_scope(
    message: str,
    raw_history: List[Dict[str, Any]],
    now: Optional[datetime] = None,
    session_id: Optional[str] = None,
    known_people: Optional[set] = None,
    has_date_ref: bool = False,
    is_crisis: bool = False,
    distress_flag: bool = False,
    is_guest: bool = False,
) -> Dict[str, Any]:
    """Combines real timestamps with Laya's typed decision to scope memory cleanly."""
    cur_dt = get_current_time(now)
    cur_utc = cur_dt.astimezone(timezone.utc)
    cur_bucket = get_time_bucket(cur_dt.hour)
    msg = (message or "").strip()

    # 1. Preliminary timestamp slice (keeps only recent burst turns as evidence for Laya)
    active_history, slice_meta = slice_present_conversation(
        raw_history, now=cur_dt, session_id=session_id, explicit_recall=False
    )
    gap_sec = slice_meta.get("gap_from_last_sec")
    prev_bucket = slice_meta.get("prev_bucket")
    bucket_changed = prev_bucket is not None and prev_bucket != cur_bucket

    # 2. Ask Laya dynamically for boundary + memory scope (zero regexes)
    laya_dec = decide_temporal_memory_scope(
        user_message=msg,
        recent_turns=active_history[-4:] if active_history else raw_history[-4:],
        gap_seconds=gap_sec,
        cur_bucket=cur_bucket,
        prev_bucket=prev_bucket,
    )
    boundary = laya_dec["boundary"]
    boundary_conf = laya_dec["boundary_confidence"]
    memory_scope = laya_dec["memory_scope"]
    scope_conf = laya_dec["memory_scope_confidence"]
    used_fallback = laya_dec["used_fallback"]

    # Require real confidence before pulling heavy external memory scopes
    if memory_scope != "present_only" and scope_conf < 0.55:
        memory_scope = "present_only"

    # If Laya detects an explicit recall of past chat, widen history window cleanly
    is_recall = (memory_scope == "recall_past_chat")
    if is_recall and slice_meta["dropped_stale_turns"] > 0:
        active_history, slice_meta = slice_present_conversation(
            raw_history, now=cur_dt, session_id=session_id, explicit_recall=True
        )
        is_fresh_burst = len(active_history) == 0
        burst_reason = "laya_recall_past_chat"
    else:
        is_fresh_burst = slice_meta["is_fresh_burst"]
        burst_reason = slice_meta["reason"]

        if not is_fresh_burst and gap_sec is not None:
            # Time-of-day shift across >=45m starts fresh unless Laya strongly says it's a continuation
            if bucket_changed and gap_sec >= BUCKET_SHIFT_GAP_SEC:
                if used_fallback or not (boundary == "continue_thread" and boundary_conf >= 0.70):
                    is_fresh_burst = True
                    burst_reason = f"bucket_shift:{prev_bucket}->{cur_bucket}"
            # Moderate silence (>=15m): let Laya decide if this is a fresh check-in/reset
            elif gap_sec >= MIN_FRESH_GAP_SEC and not used_fallback:
                if boundary == "fresh_start" and boundary_conf >= 0.55:
                    is_fresh_burst = True
                    burst_reason = f"laya_fresh_start({boundary_conf:.2f})"

        if is_fresh_burst:
            slice_meta["dropped_stale_turns"] = len(raw_history)
            active_history = []
            if session_id:
                _SESSION_BURST_FLOOR[session_id] = cur_utc.timestamp() - 1.0

    # 3. Derive clean boolean memory gates from timestamp + Laya decision
    if is_recall:
        allow_rolling_summary = True
        rolling_max_age_sec = RECALL_SUMMARY_MAX_AGE_SEC
    elif (not is_fresh_burst) and len(active_history) >= 12:
        allow_rolling_summary = True
        rolling_max_age_sec = ROLLING_SUMMARY_MAX_AGE_SEC
    else:
        allow_rolling_summary = False
        rolling_max_age_sec = 0.0

    allow_past_summaries = (not is_guest) and is_recall
    allow_personal_rag = (not is_guest) and (
        memory_scope == "personal_archive" or (used_fallback and has_date_ref)
    )
    allow_links = (not is_guest) and (memory_scope == "saved_links")

    # 4. Pure factual time anchor (no bossy style constraints)
    formatted_now = cur_dt.strftime("%a %d %b, %I:%M %p")
    if is_fresh_burst:
        gap_txt = f" after {human_gap(gap_sec)}" if gap_sec and gap_sec >= 120 else ""
        temporal_directive = f"[Time: {formatted_now} ({cur_bucket}) | New conversation{gap_txt}]"
    else:
        gap_txt = human_gap(gap_sec) if gap_sec is not None else "just now"
        temporal_directive = f"[Time: {formatted_now} ({cur_bucket}) | Ongoing chat, last turn {gap_txt}]"

    return {
        "active_history": active_history,
        "is_fresh_burst": is_fresh_burst,
        "cur_bucket": cur_bucket,
        "gap_from_last_sec": gap_sec,
        "dropped_stale_turns": slice_meta["dropped_stale_turns"],
        "burst_reason": burst_reason,
        "memory_scope": memory_scope,
        "memory_scope_confidence": scope_conf,
        "boundary": boundary,
        "boundary_confidence": boundary_conf,
        "used_fallback": used_fallback,
        "allow_rolling_summary": allow_rolling_summary,
        "rolling_max_age_sec": rolling_max_age_sec,
        "allow_past_summaries": allow_past_summaries,
        "allow_personal_rag": allow_personal_rag,
        "allow_links": allow_links,
        "temporal_directive": temporal_directive,
    }