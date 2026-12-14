from __future__ import annotations


class RealEvidenceUnavailableError(RuntimeError):
    """Indicate that the requested evaluator cannot produce real qualification."""


def require_simulation_opt_in(*, simulate: bool, require_real_evidence: bool) -> None:
    """Keep fixture generators out of production qualification paths."""
    if not isinstance(simulate, bool) or not isinstance(require_real_evidence, bool):
        raise ValueError("Evidence mode flags must be boolean")
    if require_real_evidence or not simulate:
        raise RealEvidenceUnavailableError(
            "Real Gemma qualification is unavailable in this evaluator: it generates "
            "simulated predictions or fixed measurements. No release approval can "
            "be issued. Use explicit --simulate only for fixture development."
        )
