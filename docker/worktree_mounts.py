"""Print a Compose override that makes linked worktrees usable by Git in the container."""

import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile


def output(*command):
    return subprocess.check_output(command, text=True).rstrip("\n")


root = Path(__file__).resolve().parents[1]
compose = json.loads(
    output("docker", "compose", "-f", root / "compose.yaml", "config", "--format", "json")
)
volumes = {}
for mount in compose["services"]["trn2"]["volumes"]:
    target = mount["target"]
    if target != "/workspace" and not target.startswith("/opt/verl/sources/"):
        continue
    checkout = Path(mount["source"])
    gitfile = checkout / ".git"
    if not gitfile.is_file():
        continue
    gitdir, common = output(
        "git", "-C", checkout, "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"
    ).splitlines()
    for directory in {common, gitdir}:
        if directory == common or not Path(directory).is_relative_to(common):
            volumes[directory] = {"type": "bind", "source": directory, "target": directory}
    # Relative gitfiles resolve differently at the editable package path.
    if not gitfile.read_text().startswith("gitdir: /"):
        pointers = root / ".docker-data" / "worktree-gitfiles"
        pointers.mkdir(parents=True, exist_ok=True)
        pointer = pointers / hashlib.sha256(gitdir.encode()).hexdigest()
        with NamedTemporaryFile(mode="w", dir=pointers, delete=False) as temporary:
            temporary.write(f"gitdir: {gitdir}\n")
        Path(temporary.name).replace(pointer)
        destination = target + "/.git"
        volumes[destination] = {
            "type": "bind", "source": str(pointer), "target": destination, "read_only": True
        }

override = {"services": {"trn2": {"volumes": list(volumes.values())}}}
print(json.dumps(override, indent=2).replace("$", "$$"))
