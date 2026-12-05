"""
Test runner for FEDBANK test suite.
Executes test functions in tests/ without requiring third-party test runners.
"""

import importlib
import inspect
import sys
import time
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def run_all_tests():
    test_files = sorted(Path(ROOT / "tests").glob("test_*.py"))
    total_passed = 0
    total_failed = 0
    failures = []

    print("=" * 80)
    print(f"FEDBANK TEST SUITE: Running {len(test_files)} test modules")
    print("=" * 80)

    start_time = time.time()

    for test_file in test_files:
        module_name = f"tests.{test_file.stem}"
        try:
            mod = importlib.import_module(module_name)
        except Exception as e:
            print(f"\n[FAIL] Import error in {module_name}: {e}")
            total_failed += 1
            failures.append((module_name, "import", str(e)))
            continue

        test_funcs = [
            (name, func)
            for name, func in inspect.getmembers(mod, inspect.isfunction)
            if name.startswith("test_")
        ]

        print(f"\nModule: {module_name} ({len(test_funcs)} tests)")

        for name, func in test_funcs:
            t0 = time.time()
            try:
                func()
                dt = time.time() - t0
                print(f"  [PASS] {name} ({dt:.3f}s)")
                total_passed += 1
            except Exception as e:
                dt = time.time() - t0
                print(f"  [FAIL] {name} ({dt:.3f}s): {e}")
                total_failed += 1
                failures.append((module_name, name, str(e)))

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"TEST RESULTS: {total_passed} PASSED | {total_failed} FAILED | Elapsed: {elapsed:.2f}s")
    print("=" * 80)

    if failures:
        print("\nFailures:")
        for mod, name, err in failures:
            print(f"  - {mod}.{name}: {err}")
        sys.exit(1)
    else:
        print("\nALL TESTS PASSED SUCCESSFULLY.")
        sys.exit(0)


if __name__ == "__main__":
    run_all_tests()
