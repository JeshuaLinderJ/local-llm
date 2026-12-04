#!/usr/bin/env python3
"""Read the cached oMLX port. Stdlib only, no network."""
import sys

if len(sys.argv) == 1:
    print("error: network fetch is disabled; pass --local to read the cached port",
          file=sys.stderr)
    sys.exit(2)
if len(sys.argv) == 2 and sys.argv[1] in ("--local", "-l"):
    print("8790")
    sys.exit(0)
print("usage: fetch_port.py [--local]", file=sys.stderr)
sys.exit(2)
