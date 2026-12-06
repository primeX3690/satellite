import subprocess
import sys
import native


def test_every_requirement_is_verified_by_a_tagged_test():
    r = subprocess.run([sys.executable, "tools/traceability.py"], cwd=native.ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
