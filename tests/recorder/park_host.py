"""Runs the host-side park/resume test (`park_host.cu`, built by nvcc, no GPU): exits with its status."""
import subprocess
import sys

sys.exit(subprocess.run([sys.argv[1]]).returncode)
