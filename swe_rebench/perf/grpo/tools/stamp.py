"""Pass stdin through unchanged and record when notable lines appeared: ``<epoch> <line>`` in the given file.

The startup and step marks in report.py are read from these stamps, since verl's console lines carry no
wall-clock time of their own.
"""

import re
import sys
import time

NOTABLE = re.compile(
    r"step:\d+|init|ready|[Ss]tart|[Ll]oad|weight|checkpoint|[Rr]ollout|server|compil|"
    r"Traceback|Error|OOM|placement|Ray|worker",
    re.I,
)

with open(sys.argv[1], "a", buffering=1) as stamps:
    stamps.write(f"{time.time():.1f} STAMP_START\n")
    for line in sys.stdin:
        sys.stdout.write(line)
        if NOTABLE.search(line):
            stamps.write(f"{time.time():.1f} {line[:400].rstrip()}\n")
    stamps.write(f"{time.time():.1f} STAMP_END\n")
