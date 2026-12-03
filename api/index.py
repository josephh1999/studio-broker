# Vercel serverless entry — re-exports the FastAPI app from the repo root.
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app  # noqa: E402,F401
