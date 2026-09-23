import logging
import json
import time
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable


class JSONFormatter(logging.Formatter):
    # logging prompt details, metrics and records to a dedicated db table

    def format(self, record):

        log_obj = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName
        }

        if hasattr(record, "extra_data"):
            log_obj.update(record.extra_data)
        return json.dumps(log_obj)

    def get_logger(name: str = "production-api") -> logging.Logger:
        logger = logging.getLogger(name)

        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(JSONFormatter())
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)

        return logger


class MetricsCollector:
    # collects and aggregates applicaition metrics

    def __init__(self):
        self._request_total = 0
        self._errors_total = 0
        self._latency_sum = 0.0
        self._latency_count = 0
        self._token_input = 0
        self._token_output = 0
        # add self._cache_hits
        # add self._cache_misses

    # def record_request(self, lantency_ms: float, input_tokens: int = 0, output_tokens: int = 0, error: bool = False, cache_hit: bool = False):


class RequestTimer:
    # handles request timing

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed_ms = (time.time() - self.start) * 1000


class LogStats:
    def log_data(self, text_log: str) -> str:
        logger = logging.getLogger("Database_stats")
        logger.setLevel(logging.INFO)
        file = logging.FileHandler('.read_logs.txt')
        format = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(name)s - %(message)s '
        )

        file.setFormatter(format)
        logger.addHandler(file)

        logger.info(text_log)

        return "logging was successfull"
