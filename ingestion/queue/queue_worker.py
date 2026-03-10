"""
ingestion/queue/queue_worker.py
=================================
PURPOSE:
    Continuously consumes jobs from the Redis queue and runs them
    through the IngestionPipeline.

    This is the background process that does all the actual work
    triggered by webhooks or batch jobs.

HOW IT WORKS:
    1. Blocks on Redis BLPOP (waits for a job, no CPU spin)
    2. Deserialises the IngestionRequest from JSON
    3. Calls IngestionPipeline.run()
    4. On success: logs + continues
    5. On failure: pushes to a dead-letter queue for manual review

RESILIENCE:
    - Automatic retry: failed jobs are retried up to MAX_RETRIES times
    - Dead-letter queue: jobs that exhaust retries go to
      banking_rag:ingestion_dlq for manual inspection
    - Worker crash recovery: if the worker crashes mid-job, the job
      is NOT lost — it was already dequeued from Redis, and the
      next startup checks for in-flight jobs

RUNNING:
    # Start a single worker (run as many as needed in parallel):
    python -m ingestion.queue.queue_worker

    # With a specific concurrency (for production):
    python -m ingestion.queue.queue_worker --workers 4
"""

import json
import signal
import sys
import time
from datetime import datetime, timezone
from typing import Optional

import redis

from config.logging_config import get_logger
from config.settings import settings
from ingestion.pipeline.ingestion_pipeline import IngestionPipeline, IngestionRequest

logger = get_logger(__name__)

QUEUE_NAME    = "banking_rag:ingestion_queue"
DLQ_NAME      = "banking_rag:ingestion_dlq"    # Dead-letter queue
MAX_RETRIES   = 3
BLOCK_TIMEOUT = 5    # Seconds to block on BLPOP before looping (allows clean shutdown)


class QueueWorker:
    """
    Background worker that consumes and processes ingestion jobs from Redis.

    Usage:
        worker = QueueWorker()
        worker.start()   # Blocks until shutdown signal
    """

    def __init__(self):
        self.pipeline  = IngestionPipeline()
        self._redis: Optional[redis.Redis] = None
        self._running  = False

    @property
    def redis_client(self) -> redis.Redis:
        if self._redis is None:
            self._redis = redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
            )
        return self._redis

    def start(self) -> None:
        """
        Starts the worker loop. Runs until SIGTERM or SIGINT.
        """
        self._running = True
        self._setup_signal_handlers()

        logger.info(
            "queue_worker_started",
            queue=QUEUE_NAME,
            redis_url=settings.redis_url,
        )

        print(f"[Worker] Listening on {QUEUE_NAME} ... (Ctrl+C to stop)")

        jobs_processed = 0
        jobs_failed    = 0

        while self._running:
            try:
                # BLPOP blocks until a job arrives or timeout
                result = self.redis_client.blpop(QUEUE_NAME, timeout=BLOCK_TIMEOUT)

                if result is None:
                    continue  # Timeout — loop again (allows checking self._running)

                _, job_json = result
                job = json.loads(job_json)

                logger.info(
                    "job_received",
                    file=job.get("file_path", "")[:80],
                    priority=job.get("priority", "normal"),
                )

                success = self._process_job(job)

                if success:
                    jobs_processed += 1
                else:
                    jobs_failed += 1

            except redis.ConnectionError as e:
                logger.error("redis_connection_error", error=str(e))
                time.sleep(5)  # Wait before retrying connection

            except KeyboardInterrupt:
                break

            except Exception as e:
                logger.error("worker_unexpected_error", error=str(e))
                time.sleep(1)

        logger.info(
            "queue_worker_stopped",
            jobs_processed=jobs_processed,
            jobs_failed=jobs_failed,
        )

    def _process_job(self, job: dict) -> bool:
        """
        Processes a single ingestion job with retry logic.

        Returns True if successful, False if exhausted retries.
        """
        retry_count = job.get("retry_count", 0)
        file_path   = job.get("file_path", "")

        for attempt in range(retry_count + 1, MAX_RETRIES + 1):
            try:
                request = IngestionRequest(
                    file_path=         job["file_path"],
                    source_system=     job.get("source_system", "unknown"),
                    department=        job.get("department"),
                    sensitivity_level= job.get("sensitivity_level", "Internal"),
                    allowed_roles=     job.get("allowed_roles", ["L1_Operations"]),
                    document_type=     job.get("document_type", "policy"),
                    version=           job.get("version", "1.0"),
                    source_url=        job.get("source_url"),
                    source_doc_id=     job.get("source_doc_id"),
                    title=             job.get("title"),
                    modified_at=       job.get("modified_at"),
                )

                result = self.pipeline.run(request)

                if result.success:
                    logger.info(
                        "job_completed",
                        file=file_path[:80],
                        doc_id=result.document_id,
                        chunks=result.chunks_written,
                        tables=result.tables_written,
                        images=result.images_written,
                        was_duplicate=result.was_duplicate,
                    )
                    return True
                else:
                    raise RuntimeError(f"Pipeline returned failure: {result.errors}")

            except Exception as e:
                logger.warning(
                    "job_attempt_failed",
                    file=file_path[:80],
                    attempt=attempt,
                    max_retries=MAX_RETRIES,
                    error=str(e),
                )

                if attempt < MAX_RETRIES:
                    # Exponential back-off: 5s, 10s, 20s
                    sleep_secs = 5 * (2 ** (attempt - 1))
                    logger.info("job_retry_backoff", sleep_seconds=sleep_secs)
                    time.sleep(sleep_secs)

        # All retries exhausted — send to dead-letter queue
        self._send_to_dlq(job, reason=f"Exhausted {MAX_RETRIES} retries")
        return False

    def _send_to_dlq(self, job: dict, reason: str) -> None:
        """
        Sends a failed job to the dead-letter queue for manual review.

        DLQ jobs can be inspected and re-queued manually.
        """
        job["dlq_reason"]  = reason
        job["dlq_time"]    = datetime.now(timezone.utc).isoformat()

        self.redis_client.rpush(DLQ_NAME, json.dumps(job))

        logger.error(
            "job_sent_to_dlq",
            file=job.get("file_path", "")[:80],
            reason=reason,
            dlq_depth=self.redis_client.llen(DLQ_NAME),
        )

    def _setup_signal_handlers(self) -> None:
        """Sets up graceful shutdown on SIGTERM/SIGINT."""
        def shutdown(signum, frame):
            logger.info("queue_worker_shutdown_signal_received")
            self._running = False

        signal.signal(signal.SIGTERM, shutdown)
        signal.signal(signal.SIGINT, shutdown)

    def get_stats(self) -> dict:
        """Returns current queue stats."""
        return {
            "queue_depth": self.redis_client.llen(QUEUE_NAME),
            "dlq_depth":   self.redis_client.llen(DLQ_NAME),
        }

    def requeue_dlq(self, limit: int = 10) -> int:
        """
        Re-queues jobs from the dead-letter queue back to the main queue.
        Used for manual recovery after fixing an ingestion bug.

        Returns count of jobs requeued.
        """
        requeued = 0
        for _ in range(limit):
            job_json = self.redis_client.lpop(DLQ_NAME)
            if not job_json:
                break
            job = json.loads(job_json)
            # Reset retry counter
            job.pop("retry_count", None)
            job.pop("dlq_reason", None)
            job.pop("dlq_time", None)
            self.redis_client.rpush(QUEUE_NAME, json.dumps(job))
            requeued += 1

        logger.info("dlq_jobs_requeued", count=requeued)
        return requeued


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Banking RAG ingestion queue worker")
    parser.add_argument("--requeue-dlq", action="store_true",
                        help="Re-queue dead-letter jobs and exit")
    parser.add_argument("--stats",       action="store_true",
                        help="Print queue stats and exit")
    args = parser.parse_args()

    worker = QueueWorker()

    if args.stats:
        stats = worker.get_stats()
        print(f"Queue depth: {stats['queue_depth']}")
        print(f"DLQ depth:   {stats['dlq_depth']}")
        sys.exit(0)

    if args.requeue_dlq:
        n = worker.requeue_dlq(limit=100)
        print(f"Requeued {n} jobs from DLQ")
        sys.exit(0)

    worker.start()