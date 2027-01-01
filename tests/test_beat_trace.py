#!/usr/bin/env python3
"""Host check for the beat-trace predictor. No GPU."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
script = os.path.join(ROOT, "scripts", "beat_trace.py")
rc = subprocess.call([sys.executable, script, "self-test"])
sys.exit(rc)
