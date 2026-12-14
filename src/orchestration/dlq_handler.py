from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
import shutil
import traceback
from typing import Any


@dataclass
class DeadLetterRecord:
    """Diagnostic record for a quarantined failing or corrupted job.

    Attributes:
        task_id: Identifier of the quarantined task.
        error_message: Error description or message.
        original_path: Original path to file, if any.
        quarantined_path: Path to quarantined file on disk, if any.
        traceback: Traceback string if an exception occurred.
        metadata: Additional context metadata dictionary.
    """

    task_id: str
    error_message: str
    original_path: str | None = None
    quarantined_path: str | None = None
    traceback: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DeadLetterQueue:
    """Dead-Letter Queue (DLQ) handler for isolating malformed archive payloads.

    Parameters:
        quarantine_dir: Target directory for quarantined files and diagnostic logs,
            by default "output/dead_letter".
        dlq_dir: Alternative alias for quarantine_dir, by default None.
    """

    def __init__(
        self,
        quarantine_dir: str | Path | None = None,
        dlq_dir: str | Path | None = None,
    ) -> None:
        target_dir = dlq_dir or quarantine_dir or "output/dead_letter"
        self.quarantine_dir = Path(target_dir)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)

    def quarantine_failed_job(
        self,
        file_path: str | Path,
        error: Exception | str,
        job_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Quarantine a corrupted or failing file and log diagnostic metadata.

        Parameters
        ----------
        file_path : str | Path
            Path to failing archive or source file.
        error : Exception | str
            Exception or error string triggering the failure.
        job_metadata : dict[str, Any] | None, optional
            Additional task context metadata, by default None.

        Returns
        -------
        dict[str, Any]
            Quarantine record details dictionary.
        """
        src_path = Path(file_path)
        tb_str = (
            "".join(traceback.format_exception(error))
            if isinstance(error, Exception)
            else str(error)
        )

        quarantined_file_path: str | None = None
        if src_path.exists():
            dest_file = self.quarantine_dir / src_path.name
            shutil.move(str(src_path), str(dest_file))
            quarantined_file_path = str(dest_file)

        log_data = {
            "original_path": str(src_path),
            "quarantined_path": quarantined_file_path,
            "error_message": str(error),
            "traceback": tb_str,
            "metadata": job_metadata or {},
        }

        log_file = self.quarantine_dir / f"{src_path.stem}_error.json"
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2)

        return log_data

    def quarantine(
        self,
        task_id: str,
        payload: dict[str, Any] | None = None,
        reason: Exception | str = "Max retries exceeded / worker lease expired",
    ) -> dict[str, Any]:
        """Quarantine a failed or expired task payload.

        Parameters:
            task_id: Identifier of the failing task.
            payload: Task payload dictionary, by default None.
            reason: Failure cause, by default 'Max retries exceeded / worker lease expired'.

        Returns:
            dict[str, Any]: Quarantine log record.
        """
        return self.quarantine_failed_job(
            file_path=f"redis-task-{task_id}",
            error=reason,
            job_metadata={
                "source": "redis_queue",
                "task": payload or {"task_id": task_id},
            },
        )

    def list_dead_letters(self) -> list[DeadLetterRecord]:
        """List all dead letters as structured records.

        Returns:
            list[DeadLetterRecord]: List of dead letter diagnostic records.
        """
        records: list[DeadLetterRecord] = []
        for log_file in self.quarantine_dir.glob("*_error.json"):
            try:
                with open(log_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                meta = data.get("metadata", {})
                task_meta = meta.get("task", {})
                task_id = (
                    task_meta.get("task_id")
                    or meta.get("task_id")
                    or data.get("task_id")
                    or Path(data.get("original_path", "")).stem.replace(
                        "redis-task-", ""
                    )
                )
                records.append(
                    DeadLetterRecord(
                        task_id=str(task_id),
                        error_message=str(data.get("error_message", "")),
                        original_path=data.get("original_path"),
                        quarantined_path=data.get("quarantined_path"),
                        traceback=data.get("traceback"),
                        metadata=meta,
                    )
                )
            except Exception:
                continue
        return records

    def list_quarantined_jobs(self) -> list[dict[str, Any]]:
        """List all quarantined job diagnostic records.

        Returns:
            list[dict[str, Any]]: List of diagnostic job log dictionaries.
        """
        records: list[dict[str, Any]] = []
        for log_file in self.quarantine_dir.glob("*_error.json"):
            try:
                with open(log_file, "r", encoding="utf-8") as f:
                    records.append(json.load(f))
            except Exception:
                continue
        return records

    def redrive_failed_jobs(self, target_dest_dir: str | Path) -> int:
        """Administrative re-drive attempting to restore quarantined files to processing dir.

        Parameters
        ----------
        target_dest_dir : str | Path
            Directory to move files back to for retrying.

        Returns
        -------
        int
            Number of jobs successfully re-driven.
        """
        dest_path = Path(target_dest_dir)
        dest_path.mkdir(parents=True, exist_ok=True)

        redriven_count = 0
        for log_file in list(self.quarantine_dir.glob("*_error.json")):
            try:
                with open(log_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                q_path_str = data.get("quarantined_path")
                if q_path_str:
                    q_file = Path(q_path_str)
                    if q_file.exists():
                        target_file = dest_path / q_file.name
                        counter = 1
                        while target_file.exists():
                            target_file = (
                                dest_path
                                / f"{q_file.stem}_redrive{counter}{q_file.suffix}"
                            )
                            counter += 1
                        shutil.move(str(q_file), str(target_file))
                        redriven_count += 1

                log_file.unlink()
            except Exception:
                continue

        return redriven_count
