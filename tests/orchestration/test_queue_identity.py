from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from src.orchestration.redis_queue import RedisTaskQueue, SubmissionOutcomeUnknown


@pytest.fixture
def queue() -> RedisTaskQueue:
    """Use explicit isolated memory fallback, independent of local Redis state."""
    with patch("redis.Redis.from_url", side_effect=ConnectionError):
        return RedisTaskQueue(allow_memory_fallback=True)


class TestSubmissionIdentity:
    """Preserve immutable submission identities across lifecycle transitions."""

    def test_default_ids_survive_drain_completion_and_new_instance(self, queue):
        identifiers = set()
        for _ in range(20):
            task_id = queue.push_task({"source": "synthetic"})
            assert task_id not in identifiers
            identifiers.add(task_id)
            _, lease = queue.lease_task("worker")
            assert queue.complete_task(lease)
        with patch("redis.Redis.from_url", side_effect=ConnectionError):
            restarted = RedisTaskQueue(allow_memory_fallback=True)
        assert restarted.push_task({"source": "synthetic"}) not in identifiers

    @pytest.mark.parametrize("state", ["queued", "leased", "completed"])
    def test_duplicate_payload_is_idempotent_and_mutation_rejected(self, queue, state):
        original = {"task_id": "identity", "source": {"nested": [1, 2]}}
        queue.push_task(original)
        if state != "queued":
            _, lease = queue.lease_task("worker")
            if state == "completed":
                assert queue.complete_task(lease)
        count = queue.qsize()
        assert queue.push_task(original) == "identity"
        assert queue.qsize() == count
        with pytest.raises(ValueError, match="different payload"):
            queue.push_task({**original, "source": {"nested": [3]}})
        assert queue.qsize() == count

    def test_input_mutation_does_not_change_queued_payload(self, queue):
        original = {"source": {"nested": [1]}}
        queue.push_task(original)
        original["source"]["nested"].append(2)
        assert queue.pop_task()["source"] == {"nested": [1]}

    def test_concurrent_duplicate_submissions_queue_once(self, queue):
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(lambda _: queue.push_task({"task_id": "same"}), range(32))
            )
        assert set(results) == {"same"}
        assert queue.qsize() == 1

    @pytest.mark.parametrize("identity", [None, "", 1, "../bad", "a" * 129])
    def test_invalid_explicit_identity_rejected(self, queue, identity):
        with pytest.raises(ValueError, match="identifier"):
            queue.push_task({"task_id": identity})
        assert queue.qsize() == 0

    def test_ambiguous_redis_submission_never_falls_back(self, queue):
        class DisconnectedBroker:
            def eval(self, *args):
                raise ConnectionError("reply lost")

        broker = DisconnectedBroker()
        queue.redis_client = broker
        with pytest.raises(
            SubmissionOutcomeUnknown, match="outcome is unknown"
        ) as error:
            queue.push_task({"source": "synthetic"})
        assert len(error.value.task_id) == 32
        assert queue.redis_client is broker
        assert not queue._in_memory_queue
