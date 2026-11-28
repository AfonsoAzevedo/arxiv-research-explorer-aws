"""Verify project comments use explanatory wording without terminal periods"""

import sys
import tokenize
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("app", "classification", "semantic_search", "tests")
SQL_DIR = ROOT / "sql"
CONFIG_FILES = (
    ROOT / ".gitignore",
    ROOT / "requirements-app.txt",
    ROOT / "classification/requirements-ec2.txt",
    ROOT / ".github/workflows/offline-verification.yml",
)


def terminal_period(comment):
    """Detect comments ending with a period"""
    return comment.rstrip().endswith(".")


def scan_python(path):
    """Use tokenization to distinguish Python comments from strings"""
    issues = []
    with path.open("rb") as source:
        for token in tokenize.tokenize(source.readline):
            if token.type != tokenize.COMMENT or token.string.startswith("#!"):
                continue
            if terminal_period(token.string):
                issues.append((path, token.start[0], token.string))
    return issues


def scan_lines(path, marker):
    """Inspect SQL and configuration comments without changing code"""
    issues = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith(marker) and terminal_period(line):
            issues.append((path, number, line.strip()))
    return issues


def main():
    """Exit unsuccessfully if a tracked source comment ends with a period"""
    issues = []
    for directory in CODE_DIRS:
        for path in sorted((ROOT / directory).rglob("*.py")):
            issues.extend(scan_python(path))
    for path in sorted(SQL_DIR.glob("*.sql")):
        issues.extend(scan_lines(path, "--"))
    for path in CONFIG_FILES:
        issues.extend(scan_lines(path, "#"))
    if issues:
        for path, line, comment in issues:
            print(f"{path.relative_to(ROOT)}:{line}: {comment}")
        print(f"Comment style violations: {len(issues)}")
        return 1
    print("Comment style verified: no terminal periods")
    return 0


if __name__ == "__main__":
    sys.exit(main())
