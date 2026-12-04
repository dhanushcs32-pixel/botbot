"""
context_gate.py — Timestamp Burst Slicer + Laya Message-Type Tagger

Laya ONLY tags:
  1. mode: conversational | supportive | guidance
  2. boundary: continue_thread | fresh_start (for moderate pauses >= 30m)

Memory/retrieval decisions (personal chats, past sessions, images, links, docs)
belong to Nemotron Bolt-E4B via native tool calls (tools_runtime.py).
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
from tools_runtime import ENABLE_NATIVE_TOOLS

MIN_FRESH_GAP_SEC = float(os.getenv("BOTBOT_MIN_FRESH_GAP_SEC", str(30 * 60)))
BUCKET_SHIFT_GAP_SEC = float(os.getenv("BOTBOT_BUCKET_SHIFT_GAP_SEC", str(45 * 60)))
INTERNAL_BURST_GAP_SEC = float(os.getenv("BOTBOT_INTERNAL_BURST_GAP_SEC", str(90 * 60)))
HARD_BURST_BREAK_SEC = float(os.getenv("BOTBOT_HARD_BURST_BREAK_SEC", str(150 * 60)))
ROLLING_SUMMARY_MAX_AGE_SEC = float(os.getenv("BOTBOT_ROLLING_MAX_AGE_SEC", str(90 * 60)))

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

    keep_from = 0
    for idx in range(len(scoped) - 1, 0, -1):
        t_curr = parse_timestamp_safe(scoped[idx].get("timestamp"))
        t_prev = parse_timestamp_safe(scoped[idx - 1].get("timestamp"))
        if t_curr is None or t_prev is None:
            continue
        delta = (t_curr - t_prev).total_seconds()
        b_curr = _local_bucket(scoped[idx].get("timestamp"))
        b_prev = _local_bucket(scoped[idx - 1].get("timestamp"))
        if delta >= INTERNAL_BURST_GAP_SEC:
            keep_from = idx
            break
        if not explicit_recall and b_curr != b_prev and delta >= BUCKET_SHIFT_GAP_SEC:
            keep_from = idx
            break

    active = scoped[keep_from:]
    leading_dropped = 0
    while active and active[0].get("role") == "assistant":
        active = active[1:]
        leading_dropped += 1
    return active, {
        "is_fresh_burst": len(active) == 0,
        "reason": "active_burst",
        "gap_from_last_sec": round(gap_from_last, 1),
        "cur_bucket": cur_bucket,
        "prev_bucket": prev_bucket,
        "dropped_stale_turns": dropped_by_floor + keep_from + leading_dropped,
    }


def _build_delta_time_prefix(
    cur_dt: datetime,
    cur_bucket: str,
    prev_bucket: Optional[str],
    gap_sec: Optional[float],
    is_fresh_burst: bool,
) -> str:
    day_bucket = f"{cur_dt.strftime('%a')} {cur_bucket}"
    if is_fresh_burst:
        if gap_sec is not None and gap_sec >= 86400:
            return f"[Time: {day_bucket}, after {human_gap(gap_sec).replace(' ago', '')}]"
        return f"[Time: {day_bucket}]"
    if prev_bucket and prev_bucket != cur_bucket:
        return f"[Time: now {cur_bucket}]"
    if gap_sec is not None and gap_sec >= MIN_FRESH_GAP_SEC:
        return f"[Time: {human_gap(gap_sec).replace(' ago', '')} later]"
    return ""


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
    cur_dt = get_current_time(now)
    cur_utc = cur_dt.astimezone(timezone.utc)
    cur_bucket = get_time_bucket(cur_dt.hour)
    msg = (message or "").strip()

    active_history, slice_meta = slice_present_conversation(
        raw_history, now=cur_dt, session_id=session_id, explicit_recall=False
    )
    gap_sec = slice_meta.get("gap_from_last_sec")
    prev_bucket = slice_meta.get("prev_bucket")
    bucket_changed = prev_bucket is not None and prev_bucket != cur_bucket

    # Laya acts strictly as message-type + burst-boundary tagger (zero RAG/memory orchestration)
    laya_dec = decide_temporal_memory_scope(
        user_message=msg,
        recent_turns=active_history[-4:] if active_history else raw_history[-4:],
        gap_seconds=gap_sec,
        cur_bucket=cur_bucket,
        prev_bucket=prev_bucket,
    )
    boundary = laya_dec["boundary"]
    boundary_conf = laya_dec["boundary_confidence"]
    laya_mode = laya_dec.get("mode", "conversational")
    laya_mode_conf = laya_dec.get("mode_confidence", 0.5)
    laya_mode_probs = laya_dec.get("mode_probabilities", {laya_mode: laya_mode_conf})
    used_fallback = laya_dec["used_fallback"]

    is_fresh_burst = slice_meta["is_fresh_burst"]
    burst_reason = slice_meta["reason"]

    if not is_fresh_burst and gap_sec is not None:
        if bucket_changed and gap_sec >= BUCKET_SHIFT_GAP_SEC:
            if used_fallback or not (boundary == "continue_thread" and boundary_conf >= 0.70):
                is_fresh_burst = True
                burst_reason = f"bucket_shift:{prev_bucket}->{cur_bucket}"
        elif gap_sec >= MIN_FRESH_GAP_SEC and not used_fallback:
            if boundary == "fresh_start" and boundary_conf >= 0.65:
                is_fresh_burst = True
                burst_reason = f"laya_fresh_start({boundary_conf:.2f})"

    if is_fresh_burst:
        slice_meta["dropped_stale_turns"] = len(raw_history)
        active_history = []
        if session_id:
            _SESSION_BURST_FLOOR[session_id] = cur_utc.timestamp() - 1.0

    # With native tool calling enabled, Nemotron decides via tools — never pre-dump memory
    native_tools_active = ENABLE_NATIVE_TOOLS and (not is_guest)
    allow_rolling_summary = False
    rolling_max_age_sec = 0.0
    if (not native_tools_active) and (not is_fresh_burst) and len(active_history) >= 12:
        allow_rolling_summary = True
        rolling_max_age_sec = ROLLING_SUMMARY_MAX_AGE_SEC

    user_time_prefix = _build_delta_time_prefix(
        cur_dt=cur_dt,
        cur_bucket=cur_bucket,
        prev_bucket=prev_bucket,
        gap_sec=gap_sec,
        is_fresh_burst=is_fresh_burst,
    )

    return {
        "active_history": active_history,
        "is_fresh_burst": is_fresh_burst,
        "cur_bucket": cur_bucket,
        "gap_from_last_sec": gap_sec,
        "dropped_stale_turns": slice_meta["dropped_stale_turns"],
        "burst_reason": burst_reason,
        "memory_scope": "model_tools" if native_tools_active else "present_only",
        "memory_scope_confidence": laya_mode_conf,
        "boundary": boundary,
        "boundary_confidence": boundary_conf,
        "mode": laya_mode,
        "mode_confidence": laya_mode_conf,
        "mode_probabilities": laya_mode_probs,
        "laya_latency_ms": laya_dec.get("latency_ms", 0.0),
        "used_fallback": used_fallback,
        "allow_rolling_summary": allow_rolling_summary,
        "rolling_max_age_sec": rolling_max_age_sec,
        "allow_past_summaries": False,
        "allow_personal_rag": False,
        "allow_links": False,
        "native_tools_active": native_tools_active,
        "temporal_directive": "",
        "user_time_prefix": user_time_prefix,
    }