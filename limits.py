import threading
import time
from collections import OrderedDict, deque
from datetime import datetime, timedelta, timezone
from fastapi import HTTPException
from firebase_admin import firestore

IST = timezone(timedelta(hours=5, minutes=30))
DAY_MS = 86_400_000
TRIAL_MS = 7 * DAY_MS

PLAN_LIMITS = {
    "trial": {
        "ai_plan": 12,
        "vision_steps": 12,
        "max_steps_per_task": 8,
        "screen_seconds": 600,  # 10 min
        "rpm": 4,
    },
    "free": {
        "ai_plan": 3,
        "vision_steps": 0,
        "max_steps_per_task": 0,
        "screen_seconds": 0,
        "rpm": 2,
    },
    "pro": {
        "ai_plan": 100,
        "vision_steps": 100,
        "max_steps_per_task": 15,
        "screen_seconds": 2700,  # 45 min fair-use
        "rpm": 8,
    },
}


def today_ist_key() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d")


class BoundedRateLimiter:
    """In-memory per-key limiter capped so floods don't exhaust 512 MB RAM."""

    def __init__(self, max_keys: int = 5000):
        self._max_keys = max_keys
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque] = OrderedDict()

    def _prune(self, dq: deque, cutoff: float) -> None:
        while dq and dq[0] < cutoff:
            dq.popleft()

    def can_allow(self, key: str, max_hits: int, window_sec: float = 60.0) -> bool:
        if max_hits <= 0:
            return False
        cutoff = time.monotonic() - window_sec
        with self._lock:
            dq = self._buckets.get(key)
            if dq is None:
                return True
            self._prune(dq, cutoff)
            return len(dq) < max_hits

    def record(self, key: str, window_sec: float = 60.0) -> None:
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq
            self._prune(dq, cutoff)
            dq.append(now)
            self._buckets.move_to_end(key)
            while len(self._buckets) > self._max_keys:
                self._buckets.popitem(last=False)

    def allow(self, key: str, max_hits: int, window_sec: float = 60.0) -> bool:
        if max_hits <= 0:
            return False
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq
            self._prune(dq, cutoff)
            if len(dq) >= max_hits:
                self._buckets.move_to_end(key)
                return False
            dq.append(now)
            self._buckets.move_to_end(key)
            while len(self._buckets) > self._max_keys:
                self._buckets.popitem(last=False)
            return True


ip_limiter = BoundedRateLimiter(max_keys=5000)
user_limiter = BoundedRateLimiter(max_keys=5000)
user_burst_limiter = BoundedRateLimiter(max_keys=5000)


def _limit_error(code: str, msg: str, tier: str, reset_at: str = "12:00 AM IST") -> dict:
    return {
        "ok": False,
        "detail": {
            "error": code,
            "message": msg,
            "tier": tier,
            "resetAt": reset_at,
        },
    }


def consume_quota_sync(db, uid: str, action: str, task_step: int = 1) -> dict:
    """Atomically check and increment Firestore quota. Call via asyncio.to_thread()."""
    # Coarse flood guard so rapid spam doesn't trigger extra Firestore transactions
    if not user_burst_limiter.allow(f"burst:{uid}:{action}", max_hits=12, window_sec=60.0):
        raise HTTPException(
            status_code=429,
            detail={
                "error": "rate_limited",
                "message": "Thoda ruk kar try karo (bahut fast requests aa rahi hain).",
                "resetAt": "1 min",
            },
        )

    try:
        step_num = max(1, int(task_step or 1))
    except (TypeError, ValueError):
        step_num = 1

    now_ms = int(time.time() * 1000)
    day_key = today_ist_key()
    sub_ref = db.collection("users").document(uid).collection("subscription").document("status")
    usage_ref = db.collection("users").document(uid).collection("usage").document(day_key)

    @firestore.transactional
    def _tx(transaction):
        # Firestore transactions require all reads before writes
        sub_snap = sub_ref.get(transaction=transaction)
        usage_snap = usage_ref.get(transaction=transaction)

        sub_missing = not sub_snap.exists
        sub = sub_snap.to_dict() if not sub_missing else None
        if not sub:
            sub_missing = True
            sub = {"trialStartMs": now_ms, "isPro": False, "proUntilMs": 0}

        trial_start = int(sub.get("trialStartMs") or now_ms)
        pro_until = int(sub.get("proUntilMs") or 0)
        is_pro = bool(sub.get("isPro", False)) and (pro_until == 0 or pro_until > now_ms)

        if is_pro:
            tier = "pro"
        elif (now_ms - trial_start) < TRIAL_MS:
            tier = "trial"
        else:
            tier = "free"

        cfg = PLAN_LIMITS[tier]

        if not user_limiter.can_allow(f"{uid}:{action}", max_hits=cfg["rpm"], window_sec=60.0):
            return _limit_error(
                "rate_limited",
                "Thoda ruk kar try karo (bahut fast requests aa rahi hain).",
                tier,
                reset_at="1 min",
            )

        usage = usage_snap.to_dict() if usage_snap.exists else {}
        plan_used = int(usage.get("planCalls") or 0)
        vision_used = int(usage.get("visionSteps") or 0)
        screen_sec = int(usage.get("screenSeconds") or 0)
        last_vision_ms = int(usage.get("lastVisionMs") or 0)

        if action == "plan":
            if plan_used >= cfg["ai_plan"]:
                return _limit_error(
                    "daily_plan_limit",
                    "Aaj ki AI command limit poori ho gayi hai. 12:00 AM IST par reset hogi.",
                    tier,
                )
            usage_update = {"planCalls": plan_used + 1, "tier": tier, "updatedAtMs": now_ms}
            remaining = {"planRemaining": cfg["ai_plan"] - (plan_used + 1)}

        elif action == "vision":
            if cfg["vision_steps"] <= 0:
                return _limit_error(
                    "trial_expired",
                    "7-day trial khatam ho gaya hai. Screen control ke liye upgrade chahiye.",
                    tier,
                )
            if step_num > cfg["max_steps_per_task"]:
                return _limit_error(
                    "task_step_limit",
                    f"Ek task mein max {cfg['max_steps_per_task']} steps allowed hain.",
                    tier,
                )
            if vision_used >= cfg["vision_steps"]:
                return _limit_error(
                    "daily_vision_limit",
                    "Aaj ke screen Vision steps khatam ho gaye hain. Kal 12:00 AM IST par reset honge.",
                    tier,
                )
            if screen_sec >= cfg["screen_seconds"]:
                return _limit_error(
                    "daily_screen_time_limit",
                    "Aaj ka screen control time poora ho gaya hai. Kal 12:00 AM IST par reset hoga.",
                    tier,
                )

            gap_ms = now_ms - last_vision_ms if last_vision_ms > 0 else 0
            added_sec = int(gap_ms / 1000) if 0 < gap_ms <= 120_000 else 15
            new_screen_sec = min(cfg["screen_seconds"], screen_sec + max(5, added_sec))

            usage_update = {
                "visionSteps": vision_used + 1,
                "screenSeconds": new_screen_sec,
                "lastVisionMs": now_ms,
                "tier": tier,
                "updatedAtMs": now_ms,
            }
            remaining = {
                "visionRemaining": cfg["vision_steps"] - (vision_used + 1),
                "screenSecondsLeft": cfg["screen_seconds"] - new_screen_sec,
            }
        else:
            return _limit_error("invalid_action", "Invalid quota action.", tier)

        if sub_missing:
            transaction.set(sub_ref, sub)
        transaction.set(usage_ref, usage_update, merge=True)
        return {"ok": True, "tier": tier, "rpm": cfg["rpm"], "remaining": remaining}

    res = _tx(db.transaction())
    if not res["ok"]:
        raise HTTPException(status_code=429, detail=res["detail"])

    user_limiter.record(f"{uid}:{action}", window_sec=60.0)
    return res