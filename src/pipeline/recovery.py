from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.orchestration.dlq_handler import DeadLetterQueue


class AutoHealingRecoveryManager:
    """High-level pipeline recovery manager providing auto-healing retries and DLQ isolation.

    Parameters
    ----------
    dlq_handler : DeadLetterQueue | None, optional
        DLQ handler instance, by default None.
    max_retries : int, optional
        Maximum retry attempts before quarantining file, by default 3.
    """

    def __init__(
        self, dlq_handler: DeadLetterQueue | None = None, max_retries: int = 3
    ) -> None:
        self.dlq_handler = dlq_handler or DeadLetterQueue()
        self.max_retries = max_retries

    def execute_with_auto_healing(
        self,
        file_path: str | Path,
        process_fn: Callable[[Path], dict[str, Any]],
        job_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a processing step with automatic retry loops and DLQ quarantine.

        Parameters
        ----------
        file_path : str | Path
            Path to input file to process.
        process_fn : Callable[[Path], dict[str, Any]]
            Function to execute on target file.
        job_metadata : dict[str, Any] | None, optional
            Task metadata dictionary, by default None.

        Returns
        -------
        dict[str, Any]
            Execution result dictionary.
        """
        path = Path(file_path)
        last_error: Exception | str = "Unknown error"

        for attempt in range(1, self.max_retries + 1):
            try:
                result = process_fn(path)
                return {
                    "status": "success",
                    "attempts": attempt,
                    "result": result,
                }
            except Exception as exc:
                last_error = exc

        # If retries fail, move to DLQ quarantine
        quarantine_info = self.dlq_handler.quarantine_failed_job(
            file_path=path, error=last_error, job_metadata=job_metadata
        )

        return {
            "status": "quarantined",
            "attempts": self.max_retries,
            "error": str(last_error),
            "quarantine_info": quarantine_info,
        }
