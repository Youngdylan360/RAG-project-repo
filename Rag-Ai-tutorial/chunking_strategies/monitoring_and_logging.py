import logging
import json
import time
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langsmith import traceable
from dotenv import load_dotenv


load_dotenv()


def format(record):
    log_obj = {
        "timestamp": datetime.now(timezone.utc).isoformat,
        "level": record.levelname,
        "message": record.getmessage(),
        "module": record.mudule,
        "function": record.funcName
    }

    if hasattr(record, "extra_data"):
        log_obj.update(record.extra_data)

    return json.dumps(log_obj)
