#!/usr/bin/env python3
"""Run the Forge Neo VRAM Guard acceptance tests.

    python run_tests.py                    # all tests
    python run_tests.py -v                 # verbose
    python run_tests.py TestDryRun         # a single test case
    python run_tests.py test_flush         # a single module

No GPU, no Forge checkout and no third-party packages are needed: the tests
run against fakes for the slice of Forge and Torch the guard touches.
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

#: Import order matters only in that ``tests.fakes.install()`` must run before
#: anything from ``vram_guard`` is imported; every module below does that at
#: import time and ``install()`` is idempotent.
TEST_MODULES = ("test_guard", "test_flush", "test_forensics", "test_references")


def _load_modules():
    from tests import test_flush, test_forensics, test_guard, test_references

    return {
        "test_guard": test_guard,
        "test_flush": test_flush,
        "test_forensics": test_forensics,
        "test_references": test_references,
    }


def main() -> int:
    verbosity = 2 if "-v" in sys.argv or "--verbose" in sys.argv else 1
    names = [arg for arg in sys.argv[1:] if not arg.startswith("-")]

    modules = _load_modules()
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    if not names:
        for name in TEST_MODULES:
            suite.addTests(loader.loadTestsFromModule(modules[name]))
    else:
        for name in names:
            if name in modules:
                suite.addTests(loader.loadTestsFromModule(modules[name]))
                continue

            # A bare test-case or test-method name: find the module holding it.
            for module in modules.values():
                if hasattr(module, name.split(".")[0]):
                    suite.addTests(loader.loadTestsFromName(name, module=module))
                    break
            else:
                print(f"no test named {name!r} in {', '.join(TEST_MODULES)}", file=sys.stderr)
                return 2

    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
