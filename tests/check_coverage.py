"""Report and check line and branch coverage separately after coverage run."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from coverage import Coverage


def report(name, counts):
    lines = counts["num_statements"]
    branches = counts["num_branches"]
    rates = (
        100 * counts["covered_lines"] / lines if lines else None,
        100 * counts["covered_branches"] / branches if branches else None,
    )
    cells = ["n/a" if r is None else f"{r:.2f}%" for r in rates]
    print(f"{name:<38} {cells[0]:>8} {cells[1]:>8}")
    return rates


if __name__ == "__main__":
    cov = Coverage()
    cov.load()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "coverage.json"
        cov.json_report(outfile=str(path))
        data = json.loads(path.read_text())
    if not data["meta"]["branch_coverage"]:
        raise SystemExit("Run coverage with branch measurement enabled.")
    print(f"{'Module':<38} {'Lines':>8} {'Branches':>8}")
    for name, file in data["files"].items():
        report(name, file["summary"])
    lines, branches = report("TOTAL", data["totals"])
    minimum = cov.get_option("report:fail_under")
    if lines is None or branches is None or min(lines, branches) < minimum:
        raise SystemExit(f"Both totals must reach {minimum}%.")
