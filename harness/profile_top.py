"""Summarise a samply profile saved with --save-only --unstable-presymbolicate.

usage: python harness/profile_top.py profile.json [--top 30] [--thread-name fast-unsteady]
Prints self and inclusive sample shares per symbol (one count per frame per sample)."""

from __future__ import annotations

import argparse
import bisect
import collections
import json
from pathlib import Path


def load_syms(path: Path):
    d = json.loads(path.read_text())
    strings = d["string_table"]
    libs = {}
    for lib in d["data"]:
        tab = sorted(lib["symbol_table"], key=lambda e: e["rva"])
        libs[lib["debug_name"].lower()] = (
            [e["rva"] for e in tab],
            [(e["rva"] + e["size"], strings[e["symbol"]]) for e in tab],
        )
    return libs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    p = Path(a.profile)
    prof = json.loads(p.read_text())
    syms = load_syms(p.with_name(p.stem + ".syms.json"))
    libs = prof["libs"]
    self_c, incl_c = collections.Counter(), collections.Counter()
    total = 0
    for th in prof["threads"]:
        strings = th.get("stringArray") or th.get("stringTable", {}).get("_array", [])
        st, fr, fu, rs = th["stackTable"], th["frameTable"], th["funcTable"], th["resourceTable"]

        def name_of(frame: int) -> str:
            func = fr["func"][frame]
            res = fu["resource"][func]
            addr = fr["address"][frame]
            if res is not None and res >= 0 and addr is not None and addr >= 0:
                lib = libs[rs["lib"][res]]
                key = lib["debugName"].lower()
                if key in syms:
                    starts, ends = syms[key]
                    k = bisect.bisect_right(starts, addr) - 1
                    if k >= 0 and addr < ends[k][0]:
                        return ends[k][1]
                return f"{lib['name']}!0x{addr:x}"
            return strings[fu["name"][func]]

        cache: dict[int, str] = {}
        for s in th["samples"]["stack"]:
            if s is None:
                continue
            total += 1
            seen = set()
            first = True
            while s is not None:
                f = st["frame"][s]
                n = cache.get(f) or cache.setdefault(f, name_of(f))
                if first:
                    self_c[n] += 1
                    first = False
                if n not in seen:
                    incl_c[n] += 1
                    seen.add(n)
                s = st["prefix"][s]
    print(f"samples: {total}")
    print("\n## self")
    for n, c in self_c.most_common(a.top):
        print(f"{100 * c / total:6.2f}%  {n[:150]}")
    print("\n## inclusive")
    for n, c in incl_c.most_common(a.top):
        print(f"{100 * c / total:6.2f}%  {n[:150]}")


if __name__ == "__main__":
    main()
