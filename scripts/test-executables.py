#!/usr/bin/env python3
"""Print the test executables that a `cargo test --no-run --message-format=json` run built.

Usage: cargo test ... --no-run --message-format=json | python -I scripts/test-executables.py
"""
import json
import sys

for line in sys.stdin:
    try:
        msg = json.loads(line)
    except ValueError:
        continue
    if msg.get("reason") == "compiler-artifact" and msg.get("profile", {}).get("test") and msg.get("executable"):
        print(msg["executable"])
