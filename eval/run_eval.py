"""
Runs every case in test_cases.json against a running API (default
http://localhost:8000) and checks whether the expected source files showed
up in the citations. For out_of_corpus cases, "pass" means the API returned
no citations (i.e. it said it couldn't find an answer instead of inventing
one).

Usage:
    python -m eval.run_eval [--base-url http://localhost:8000]

Prints a pass/fail line per case and writes updated pass_fail_notes back into
test_cases.json so the notes are there for the README/repo.
"""
import argparse
import json
from pathlib import Path

import requests

TEST_CASES_PATH = Path(__file__).parent / "test_cases.json"


def run(base_url: str) -> None:
    cases = json.loads(TEST_CASES_PATH.read_text())
    passed = 0

    for case in cases:
        resp = requests.post(f"{base_url}/ask", json={"question": case["question"]}, timeout=60)
        resp.raise_for_status()
        body = resp.json()
        cited_files = {c["source_file"] for c in body["citations"]}

        if case["type"] == "in_corpus":
            expected = set(case["expected_source_files"])
            ok = bool(expected & cited_files)
            note = f"cited={sorted(cited_files)}" if ok else f"FAIL expected one of {sorted(expected)}, got {sorted(cited_files)}"
        else:  # out_of_corpus
            ok = len(cited_files) == 0
            note = "correctly found nothing" if ok else f"FAIL invented citations: {sorted(cited_files)}"

        case["pass_fail_notes"] = note
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] #{case['id']}: {case['question'][:70]}")

    TEST_CASES_PATH.write_text(json.dumps(cases, indent=2) + "\n")
    print(f"\n{passed}/{len(cases)} passed. Notes written back to {TEST_CASES_PATH.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    run(args.base_url)
