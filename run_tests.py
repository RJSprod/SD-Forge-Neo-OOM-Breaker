#!/usr/bin/env python3
"""Run the Forge Neo VRAM Guard acceptance tests.

    python run_tests.py            # all tests
    python run_tests.py -v         # verbose
    python run_tests.py TestDryRun # a single test case

No GPU, no Forge checkout and no third-party packages are needed: the tests
run against fakes for the slice of Forge and Torch the guard touches.
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main() -> int:
    verbosity = 2 if "-v" in sys.argv or "--verbose" in sys.argv else 1
    names = [arg for arg in sys.argv[1:] if not arg.startswith("-")]

    from tests import test_guard

    loader = unittest.TestLoader()
    if names:
        suite = unittest.TestSuite()
        for name in names:
            suite.addTests(loader.loadTestsFromName(name, module=test_guard))
    else:
        suite = loader.loadTestsFromModule(test_guard)

    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
