"""Password check and failed-attempt limiter for the optional app password.

Kept free of Streamlit imports so it can be unit-tested on its own.
"""

import hmac
import threading
import time


class AuthRateLimiter:
    """In-memory cooldown limiter for failed password attempts (one per client)."""

    def __init__(self, max_attempts: int = 5, lockout_seconds: float = 60.0):
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_seconds
        self._failures = 0
        self._locked_until = 0.0
        self._lock = threading.Lock()

    def _clear_expired_lockout(self, now: float) -> None:
        if self._locked_until > 0.0 and now >= self._locked_until:
            self._failures = 0
            self._locked_until = 0.0

    def remaining_lockout_seconds(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        with self._lock:
            self._clear_expired_lockout(current)
            return max(0.0, self._locked_until - current)

    def record_failure(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        with self._lock:
            self._clear_expired_lockout(current)
            self._failures += 1
            if self._failures >= self.max_attempts:
                self._locked_until = current + self.lockout_seconds
            return max(0.0, self._locked_until - current)

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._locked_until = 0.0


def verify_password(entered: str, expected: str) -> bool:
    """Constant-time password comparison; empty values never match."""
    if not entered or not expected:
        return False
    return hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8"))
