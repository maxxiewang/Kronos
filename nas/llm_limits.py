"""Keep market discovery separate from the model response budget."""
import os

OPEN_WINDOW_SECONDS = 240
MODEL_TIMEOUT_SECONDS = int(os.getenv("LLM_MODEL_TIMEOUT_SECONDS", "600"))
if MODEL_TIMEOUT_SECONDS <= 0:
    raise ValueError("LLM_MODEL_TIMEOUT_SECONDS must be positive")
