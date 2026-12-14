"""Patch uni-agent v0.1.1's log dispatcher so a fork cannot deadlock (applied by install.sh at image build).

``_LogFileDispatch._reinit_after_fork`` runs in every forked child, which includes each ``docker exec`` a
sandbox tool starts. It called ``close()`` on the file objects inherited from the parent. If the parent's
log-writer thread was flushing one of them at fork time (slow on a network file system), the child inherits
that buffer's lock in the held state and ``close()`` blocks forever. The parent then waits on the child's
exec forever, so the episode hangs right after a model reply. The patch only closes the raw descriptors and
keeps the wrappers referenced, so the child never finalizes them.
"""

import sys
from pathlib import Path

path = Path(sys.argv[1]) / "uni_agent" / "logging" / "handlers.py"
text = path.read_text()
old = """            try:
                os.close(file_obj.fileno())
            except (OSError, ValueError):
                pass
            try:
                file_obj.close()
            except (OSError, ValueError):
                pass
"""
new = """            try:
                os.close(file_obj.fileno())
            except (OSError, ValueError):
                pass
        # Never close() the inherited wrappers: the parent's writer thread may have held their buffer lock at
        # fork time, and close() would block the child forever. Keep them referenced so they are never finalized.
        self._fork_orphans = list(self._files.values())
"""
if new in text:
    sys.exit(0)
if text.count(old) != 1:
    sys.exit(f"{path}: unexpected _reinit_after_fork; review the patch for this uni-agent revision")
path.write_text(text.replace(old, new))
print(f"patched {path}")
