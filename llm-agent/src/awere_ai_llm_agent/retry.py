"""Classify provider faults and isolate wall-clock waiting."""

import re
import time
from dataclasses import dataclass
from fractions import Fraction

import awere_sdk as sdk

from .jsonschema_subset import loads

DEFAULT_WAITS = ("2", "10", "30", "90")


@dataclass(frozen=True)
class Fault:
    code: str
    retryable: bool


def http_fault(reply: sdk.Fetched) -> Fault | None:
    if reply.status == 200:
        # Some streaming requests receive a JSON error instead of an SSE body.
        if reply.body.lstrip().startswith(b"{"):
            try:
                payload = loads(reply.body)
            except ValueError:
                return None
            if isinstance(payload, dict) and payload.get("error") is not None:
                return Fault("provider_error", True)
        return None
    return Fault("http_error", reply.status in (408, 429) or 500 <= reply.status <= 599)


def network_fault(error: sdk.NetworkError, uncertain: bool) -> Fault:
    retryable = error.outcome == "failed" or (error.outcome == "uncertain" and uncertain)
    return Fault(error.code, retryable)


def retry_after(value: str | None, cap: Fraction) -> Fraction | None:
    if value is None or not re.fullmatch(r"[0-9]+", value.strip()):
        return None
    # Compare against the cap before converting untrusted, arbitrarily long digits.
    digits = value.strip().lstrip("0") or "0"
    if len(digits) > len(str(int(cap))):
        return cap
    return min(Fraction(max(1, int(digits))), cap)


def schedule(policy) -> tuple[list[Fraction], Fraction]:
    waits = DEFAULT_WAITS if policy.waits is None else policy.waits
    return list(map(Fraction, waits)), max(Fraction(1), Fraction(policy.retry_after_cap))


def wait(seconds: Fraction) -> None:
    time.sleep(float(seconds))
