"""
api/index.py — Vercel Serverless Function WSGI Entry Point for ReclaimX.
"""

import os
import sys

# Ensure project root is on sys.path when invoked from api/index.py
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app import app  # noqa: E402

application = app
