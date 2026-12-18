"""Resolve RVAs (hex, e.g. 32560) to symbols with an MSVC linker map (/MAP).
usage: python harness/map_rva.py fast-unsteady.map RVA [RVA ...]"""
import bisect
import re
import sys

base = None
syms = []
for line in open(sys.argv[1], encoding="latin-1"):
    # The map header names the image base ("Preferred load address is ...").
    p = re.match(r"\s*Preferred load address is ([0-9a-f]+)", line, re.I)
    if p:
        base = int(p.group(1), 16)
        continue
    m = re.match(r"\s*[0-9a-f]{4}:[0-9a-f]{8}\s+(\S+)\s+([0-9a-f]{16})\s", line)
    if m and base is not None:
        syms.append((int(m.group(2), 16) - base, m.group(1)))
syms.sort()
keys = [s[0] for s in syms]
for a in sys.argv[2:]:
    r = int(a, 16)
    k = bisect.bisect_right(keys, r) - 1
    print(f"{a:>8}  {syms[k][1][:160] if k >= 0 else '?'}  (+0x{r - syms[k][0]:x})")
