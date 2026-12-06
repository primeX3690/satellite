import shutil
import subprocess
import pytest
import native


def _run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


@pytest.mark.skipif(not (native.have("gcc") and native.have("make")), reason="no C toolchain")
def test_c_flight_core_quality_gates():
    # verifies: REQ-CORE-10
    d = native.ROOT / "flight" / "c"
    r = _run(["make", "-s", "sanitize"], d)                       # ASan + UBSan, strict warnings as errors
    assert r.returncode == 0 and " 0 failures" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
    if shutil.which("cppcheck"):
        r = _run(["make", "-s", "cppcheck"], d)
        assert r.returncode == 0, r.stdout + r.stderr
    if shutil.which("valgrind"):
        r = _run(["make", "-s", "valgrind"], d)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]


@pytest.mark.skipif(not (native.have("g++") and native.have("make")), reason="no C++ toolchain")
def test_cpp_kernels_quality_gates():
    # verifies: REQ-CORE-10
    d = native.ROOT / "cpp"
    r = _run(["make", "-s", "sanitize"], d)
    assert r.returncode == 0 and " 0 failures" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
    if shutil.which("cppcheck"):
        r = _run(["make", "-s", "cppcheck"], d)
        assert r.returncode == 0, r.stdout + r.stderr


def test_flight_core_has_no_dynamic_memory():
    # verifies: REQ-CORE-10
    forbidden = ("malloc", "calloc", "realloc", "free(", "strdup")
    for f in (native.ROOT / "flight" / "c" / "src").glob("*.c"):
        text = f.read_text()
        assert not any(tok in text for tok in forbidden), f"{f.name} uses dynamic memory"
