from src.auth import AuthRateLimiter, verify_password


def test_verify_password():
    assert verify_password("secret", "secret")
    assert not verify_password("Secret", "secret")
    assert not verify_password("", "secret")
    assert not verify_password("secret", "")


def test_lockout_starts_after_max_attempts():
    limiter = AuthRateLimiter(max_attempts=3, lockout_seconds=60)
    assert limiter.record_failure(now=0) == 0
    assert limiter.record_failure(now=1) == 0
    assert limiter.record_failure(now=2) == 60
    assert limiter.remaining_lockout_seconds(now=32) == 30


def test_lockout_expires_and_resets_the_counter():
    limiter = AuthRateLimiter(max_attempts=2, lockout_seconds=10)
    limiter.record_failure(now=0)
    limiter.record_failure(now=0)
    assert limiter.remaining_lockout_seconds(now=10) == 0
    # After expiry a single new failure must not lock again immediately.
    assert limiter.record_failure(now=11) == 0


def test_success_clears_failures():
    limiter = AuthRateLimiter(max_attempts=2, lockout_seconds=10)
    limiter.record_failure(now=0)
    limiter.record_success()
    assert limiter.record_failure(now=1) == 0
