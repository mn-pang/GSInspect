"""Backward-compatible re-export of :mod:`gsinspect.evidence`."""

from ..evidence import (allowed_flags, check_confirmed, load_evidence_rules,
                        measurement_flags, suggestion)

__all__ = ["allowed_flags", "check_confirmed", "load_evidence_rules",
           "measurement_flags", "suggestion"]
