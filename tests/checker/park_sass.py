"""The cursor's park / resume on the pinned toolkit's build of `examples/checker/park.cu` (sm_90a): the same register-heavy
region (100 clock reads live at once) in a kernel that keeps its cursor live through it and one that parks it. The parked
kernel holds the cursor's registers nowhere in the region: it needs fewer registers than the held one, neither spills,
and it holds one 16-byte store and one 16-byte load (the park and the resume) where the held one holds none; the region's
reads lie between the store and the load. Arguments: the build's `.sass` and `.res` text."""

import re
import sys
from pathlib import Path


def functions(text):
    out = {}
    for f in re.split(r"(?=^\s*Function : )", text, flags=re.M):
        m = re.match(r"\s*Function : (\S+)", f)
        if m:
            out[m.group(1)] = f
    return out


def main(sass, res):
    fn = functions(Path(sass).read_text())
    usage = {}
    for name, regs, local in re.findall(r"Function (\w+):\s*\n\s*REG:(\d+) .*?LOCAL:(\d+)", Path(res).read_text()):
        usage[name] = (int(regs), int(local))
    problems = []
    held, parked = usage["held_cursor"], usage["parked_cursor"]
    if parked[0] > held[0] - 2:
        problems.append(f"the parked kernel is not smaller: parked {parked[0]} registers, held {held[0]}")
    if held[1] or parked[1]:
        problems.append(f"a build spills to local memory: held {held[1]}, parked {parked[1]} bytes")
    st = re.compile(r"\bST\.E\.128\b")
    ld = re.compile(r"\bLD\.E\.128\b")
    if len(st.findall(fn["parked_cursor"])) != 1 or len(ld.findall(fn["parked_cursor"])) != 1:
        problems.append("the parked kernel does not hold exactly one 16-byte park store and one resume load")
    if st.search(fn["held_cursor"]) or ld.search(fn["held_cursor"]):
        problems.append("the held kernel holds a 16-byte store or load")
    body = fn["parked_cursor"]
    s, l = st.search(body), ld.search(body)
    if s and l and not s.start() < l.start():
        problems.append("the resume's load comes before the park's store")
    elif s and l:
        reads = len(re.findall(r"CS2R|S2UR\s+\w+, SR_CLOCK", body[s.start():l.start()]))
        if reads < 100:
            problems.append(f"the region's clock reads do not lie between the park and the resume: {reads} of 100")
    for p in problems:
        print(p, file=sys.stderr)
    if problems:
        return 1
    print(f"registers: held {held[0]}, parked {parked[0]}; no spills; the region lies between the park and the resume")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
