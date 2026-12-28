"""Select CPU tests from a diff. A new branch or unknown change gets all CPU checks."""

import subprocess
import sys

SCOPES = {
    "audio_io.py": {"test_audio_io.py"},
    "turns.py": {"test_turns.py"},
    "local_model.py": {"test_local_model.py"},
    "engine.py": {"test_turns.py", "test_local_model.py"},
    "haru_engine.py": {"test_turns.py", "test_local_model.py"},
}


def select(paths):
    checks = set()
    for path in paths:
        if path.endswith(".md") or path == "LICENSE":
            continue
        if path in {"tests/test_audio_io.py", "tests/test_local_model.py", "tests/test_turns.py"}:
            path = path.removeprefix("tests/test_")
        if path not in SCOPES:
            return "all"
        checks.update(SCOPES[path])
    return " ".join("tests/" + test for test in sorted(checks))


def changed(base):
    if not base or not base.strip("0"):
        return "all"
    diff = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", base, "HEAD", "--"],
        stdout=subprocess.PIPE,
    )
    if diff.returncode:
        return "all"
    return select(diff.stdout.decode().split("\0")[:-1])


if __name__ == "__main__":
    print(changed(sys.argv[1]))
