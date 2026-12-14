from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.orchestration.distributed_worker import DistributedGPUWorker
from src.orchestration.publication_store import PublicationStore
from src.orchestration.redis_queue import BrokerOutcomeUnknown, RedisTaskQueue


@pytest.fixture
def broker():
    """Use a controllable clock and explicit in-memory broker."""
    clock = [1000.0]
    with patch("redis.Redis.from_url", side_effect=ConnectionError):
        queue = RedisTaskQueue(allow_memory_fallback=True, clock=lambda: clock[0])
    queue.push_task({"task_id": "publication", "source": "synthetic"})
    return queue, clock


def _artifact(store, lease, content):
    path = store.attempt_directory(lease) / "test.feedpak"
    path.write_bytes(content)
    return store.prepare(lease, path)


class TestPublicationFencing:
    """Separate private bytes from the broker's one committed publication."""

    def test_expired_prepared_object_cannot_replace_new_winner(self, broker, tmp_path):
        queue, clock = broker
        store = PublicationStore(tmp_path)
        _, old = queue.lease_task("old", lease_duration_sec=1)
        old_receipt = _artifact(store, old, b"old private bytes")
        assert queue.get_publication("publication") is None
        clock[0] += 2
        queue.reap_stale_leases()
        _, current = queue.lease_task("new")
        current_receipt = _artifact(store, current, b"new private bytes")
        assert not queue.complete_task(old, old_receipt)
        assert queue.get_publication("publication") is None
        with pytest.raises(ValueError, match="current lease"):
            queue.complete_task(current, old_receipt)
        assert queue.complete_task(current, current_receipt)
        assert not queue.complete_task(old, old_receipt)
        assert queue.get_publication("publication") == current_receipt
        assert (
            store.verify(queue.get_publication("publication")).read_bytes()
            == b"new private bytes"
        )
        current_receipt["size"] = 1
        assert queue.get_publication("publication")["size"] != 1

    def test_worker_does_not_report_stale_artifact_as_completed(self, broker, tmp_path):
        queue, clock = broker
        task, lease = queue.lease_task("old", lease_duration_sec=1)
        worker = DistributedGPUWorker(task_queue=queue, publication_root=tmp_path)

        def handler(work):
            path = Path(work["output_dir"]) / "old.feedpak"
            path.write_bytes(b"stale")
            clock[0] += 2
            queue.reap_stale_leases()
            return {"artifact": str(path)}

        result = worker.process_single_task(task, handler, lease)
        assert result["status"] == "lease_lost"
        assert result["output"] == {}
        assert worker.processed_tasks_count == 0
        assert queue.get_publication(task["task_id"]) is None
        assert queue.qsize() == 1

    def test_lost_completion_reply_retains_receipt_without_compensation(
        self, broker, tmp_path
    ):
        queue, _ = broker
        task, lease = queue.lease_task("worker")
        worker = DistributedGPUWorker(task_queue=queue, publication_root=tmp_path)
        complete = queue.complete_task

        def lose_reply(*args, **kwargs):
            assert complete(*args, **kwargs)
            raise BrokerOutcomeUnknown("complete")

        def handler(work):
            path = Path(work["output_dir"]) / "result.feedpak"
            path.write_bytes(b"synthetic receipt fixture")
            return {"artifact": str(path)}

        with patch.object(queue, "complete_task", side_effect=lose_reply), patch.object(
            queue, "fail_task"
        ) as compensate:
            result = worker.process_single_task(task, handler, lease)
        assert result["status"] == "broker_unknown"
        compensate.assert_not_called()
        receipt = queue.get_publication(task["task_id"])
        assert worker.publication_store.verify(receipt).is_file()
        assert queue.qsize() == 0

    def test_corrupt_object_is_not_served_from_its_receipt(self, broker, tmp_path):
        queue, _ = broker
        store = PublicationStore(tmp_path)
        _, lease = queue.lease_task("worker")
        receipt = _artifact(store, lease, b"original")
        assert queue.complete_task(lease, receipt)
        store.verify(receipt).write_bytes(b"modified")
        with pytest.raises(ValueError, match="digest changed"):
            store.verify(queue.get_publication("publication"))

    def test_oversized_or_outside_attempt_file_cannot_be_prepared(
        self, broker, tmp_path
    ):
        queue, _ = broker
        store = PublicationStore(tmp_path / "store", max_bytes=4)
        _, lease = queue.lease_task("worker")
        outside = tmp_path / "outside.feedpak"
        outside.write_bytes(b"abcd")
        with pytest.raises(ValueError, match="inside the owned attempt"):
            store.prepare(lease, outside)
        path = store.attempt_directory(lease) / "large.feedpak"
        path.write_bytes(b"12345")
        with pytest.raises(ValueError, match="byte limit"):
            store.prepare(lease, path)
        assert queue.get_publication("publication") is None
