"""Check relative inline links in tracked project Markdown, including images."""

from pathlib import Path
import posixpath
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit


def main():
    paths = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    targets = set(paths)
    for path in paths:
        targets.update(p.as_posix() for p in Path(path).parents)
    missing = []
    for doc in paths:
        if not doc.endswith(".md") or doc.startswith("vendor/"):
            continue
        text = Path(doc).read_text(encoding="utf-8")
        for line, content in enumerate(text.splitlines(), 1):
            for link in re.findall(r"\]\(([^)]+)\)", content):
                url = urlsplit(link.strip("<>"))
                if url.scheme or url.netloc or not url.path:
                    continue
                target = posixpath.join(posixpath.dirname(doc), unquote(url.path))
                if posixpath.normpath(target) not in targets:
                    missing.append(f"{doc}:{line}: missing target {link}")
    if missing:
        sys.exit("\n".join(missing))


if __name__ == "__main__":
    main()
