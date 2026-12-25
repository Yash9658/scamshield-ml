"""Multi-message campaign session tracker (Redis-backed when REDIS_URL is set).

Fixes the common multi-worker bug: when running >1 Uvicorn worker, pass REDIS_URL so
session risk history is shared across workers. In single-worker mode (--workers 1),
a TTL-bounded OrderedDict keeps memory strictly capped.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import OrderedDict
from typing import Any

logger = logging.getLogger(__name__)


class SessionTracker:
    """Tracks per-sender/session scam escalations and repeated suspicious domains."""

    def __init__(
        self,
        cfg: dict[str, Any],
        redis_client: Any | None = None,
    ) -> None:
        s_cfg = cfg.get("session", {})
        self.max_events = int(s_cfg.get("max_events", 25))
        self.ttl_seconds = int(s_cfg.get("ttl_seconds", 3600))
        self.max_sessions = int(s_cfg.get("max_sessions", 10000))
        self.escalation_min_hits = int(s_cfg.get("escalation_min_hits", 2))
        self.escalation_boost = float(s_cfg.get("escalation_boost", 0.15))
        self.repeat_domain_boost = float(s_cfg.get("repeat_domain_boost", 0.10))

        self._redis = redis_client
        self._memory: OrderedDict[str, tuple[float, list[dict[str, Any]]]] = OrderedDict()

    @classmethod
    def from_env(cls, cfg: dict[str, Any]) -> SessionTracker:
        redis_url = os.environ.get("REDIS_URL", "").strip()
        if not redis_url:
            return cls(cfg=cfg, redis_client=None)
        try:
            import redis

            client = redis.from_url(redis_url, decode_responses=True, socket_timeout=2)
            client.ping()
            logger.info("SessionTracker connected to Redis.")
            return cls(cfg=cfg, redis_client=client)
        except Exception as exc:
            logger.warning("Redis unavailable (%s); falling back to in-memory sessions.", exc)
            return cls(cfg=cfg, redis_client=None)

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "memory"

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, (ts, _) in self._memory.items() if now - ts > self.ttl_seconds]
        for key in expired:
            self._memory.pop(key, None)
        while len(self._memory) > self.max_sessions:
            self._memory.popitem(last=False)

    def _load_events(self, session_id: str) -> list[dict[str, Any]]:
        if self._redis is not None:
            raw = self._redis.get(f"scamshield:session:{session_id}")
            return json.loads(raw) if raw else []
        now = time.time()
        self._evict_expired(now)
        entry = self._memory.get(session_id)
        if not entry:
            return []
        self._memory.move_to_end(session_id)
        return list(entry[1])

    def _save_events(self, session_id: str, events: list[dict[str, Any]]) -> None:
        trimmed = events[-self.max_events :]
        if self._redis is not None:
            self._redis.setex(
                f"scamshield:session:{session_id}",
                self.ttl_seconds,
                json.dumps(trimmed),
            )
            return
        now = time.time()
        self._memory[session_id] = (now, trimmed)
        self._memory.move_to_end(session_id)
        self._evict_expired(now)

    def record_and_score(
        self,
        session_id: str,
        base_score: float,
        is_scam: bool,
        primary_domain: str,
        route_taken: str,
        threshold: float,
    ) -> dict[str, Any]:
        """Record an event and apply campaign escalation + repeat-domain risk boosts."""
        history = self._load_events(session_id)
        prior_scam_hits = sum(1 for e in history if e.get("is_scam"))
        prior_same_domain_hits = sum(
            1
            for e in history
            if primary_domain and e.get("domain") == primary_domain and e.get("is_scam")
        )

        boost = 0.0
        reasons: list[str] = []
        if prior_scam_hits >= self.escalation_min_hits:
            boost += self.escalation_boost
            reasons.append("multi_message_escalation")
        if prior_same_domain_hits >= 1:
            boost += self.repeat_domain_boost
            reasons.append("repeated_flagged_domain")

        adjusted_score = min(1.0, base_score + boost)
        adjusted_is_scam = bool(is_scam or adjusted_score >= threshold)

        history.append(
            {
                "ts": round(time.time(), 2),
                "base_score": round(base_score, 4),
                "adjusted_score": round(adjusted_score, 4),
                "is_scam": adjusted_is_scam,
                "domain": primary_domain,
                "route": route_taken,
            }
        )
        self._save_events(session_id, history)

        return {
            "session_id": session_id,
            "event_count": len(history),
            "prior_scam_hits": prior_scam_hits,
            "session_boost": round(boost, 4),
            "escalation_reasons": reasons,
            "adjusted_score": round(adjusted_score, 4),
            "adjusted_is_scam": adjusted_is_scam,
        }

    def summary(self, session_id: str) -> dict[str, Any]:
        events = self._load_events(session_id)
        domains = sorted({e["domain"] for e in events if e.get("domain")})
        return {
            "session_id": session_id,
            "backend": self.backend,
            "event_count": len(events),
            "scam_hits": sum(1 for e in events if e.get("is_scam")),
            "peak_score": max((float(e.get("adjusted_score", 0.0)) for e in events), default=0.0),
            "observed_domains": domains,
        }

    def clear(self, session_id: str) -> None:
        if self._redis is not None:
            self._redis.delete(f"scamshield:session:{session_id}")
        else:
            self._memory.pop(session_id, None)
