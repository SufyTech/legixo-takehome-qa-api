import argparse
import json
import time
from pathlib import Path

import requests

TEST_CASES_PATH = Path(__file__).parent / "test_cases.json"


def run(base_url: str) -> None:
    cases = json.loads(TEST_CASES_PATH.read_text())
    passed = 0

    for case in cases:
        try:
            resp = requests.post(f"{base_url}/ask", json={"question": case["question"]}, timeout=60)
            resp.raise_for_status()
            body = resp.json()
            cited_files = {c["source_file"] for c in body["citations"]}

            if case["type"] == "in_corpus":
                expected = set(case["expected_source_files"])
                ok = bool(expected & cited_files)
                note = f"cited={sorted(cited_files)}" if ok else f"FAIL expected one of {sorted(expected)}, got {sorted(cited_files)}"
            else:
                ok = len(cited_files) == 0
                note = "correctly found nothing" if ok else f"FAIL invented citations: {sorted(cited_files)}"

        except requests.exceptions.HTTPError as e:
            ok = False
            note = f"FAIL HTTP {e.response.status_code}: {e.response.text[:300]}"
        except Exception as e:
            ok = False
            note = f"FAIL exception: {type(e).__name__}: {e}"

        case["pass_fail_notes"] = note
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] #{case['id']}: {case['question'][:70]}")
        if not ok:
            print(f"    -> {note}")

        time.sleep(1.5)

    TEST_CASES_PATH.write_text(json.dumps(cases, indent=2) + "\n")
    print(f"\n{passed}/{len(cases)} passed. Notes written back to {TEST_CASES_PATH.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    run(args.base_url)
