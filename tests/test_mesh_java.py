"""Cross-validation: the Java mesh engine must produce metrics identical to the Python reference."""
import random
import subprocess
import pytest
import native
from mesh import scenario as S
from mesh.sim import Sim

pytestmark = pytest.mark.skipif(not native.have("javac") or not native.have("java"), reason="no JDK")
JAVA = native.ROOT / "java"


@pytest.fixture(scope="module", autouse=True)
def built():
    subprocess.run(["make", "-s", "all"], cwd=JAVA, check=True)


def _java(tmp_path, sc):
    f = tmp_path / "s.txt"
    f.write_text(S.dumps(sc))
    r = subprocess.run(["java", "-cp", str(JAVA / "build"), "prime.mesh.Mesh", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return {l.split()[0]: int(l.split()[1]) for l in r.stdout.strip().splitlines()}


def _random_scenario(seed):
    rnd = random.Random(seed)
    n, g = rnd.randint(8, 18), 2
    base = set()
    for i in range(1, n):                                                  # random spanning tree + extra edges
        base.add((rnd.randrange(i), i))
    while len(base) < int(n * 1.6):
        a, b = sorted(rnd.sample(range(n), 2)); base.add((a, b))
    snaps = []
    for k in range(3):
        isl = [(a, b, rnd.randint(1000, 20000), rnd.choice([200_000, 1_000_000, 10_000_000])) for a, b in sorted(base) if rnd.random() > (0.15 if k else 0.0)]
        gw = sorted({(rnd.randrange(n), n + rnd.randrange(g), rnd.randint(1000, 8000), 5_000_000) for _ in range(rnd.randint(1, 4))})
        snaps.append({"t": k * 12_000_000, "isl": isl, "gw": gw})
    flows = [dict(src=rnd.randrange(n), dst=rnd.choice([-1, n, n + 1]), start=rnd.randint(4_000_000, 6_000_000),
                  interval=rnd.choice([5000, 20_000, 50_000]), count=rnd.randint(200, 800), size=rnd.choice([200, 800, 1500])) for _ in range(3)]
    fails = []
    if rnd.random() < 0.8:
        fails.append(dict(t=rnd.randint(8, 16) * 1_000_000, dur=rnd.choice([0, 6_000_000]), kind="node", a=rnd.randrange(n)))
    if rnd.random() < 0.6:
        a, b = sorted(rnd.choice(sorted(base))); fails.append(dict(t=rnd.randint(8, 20) * 1_000_000, dur=rnd.choice([0, 5_000_000]), kind="link", a=a, b=b))
    return {"n": n, "g": g, "end": 36_000_000, "params": {"queue_cap_bytes": 20_000}, "topo": snaps, "flows": flows, "fails": fails}


@pytest.mark.parametrize("seed", range(12))
def test_java_equals_python_on_random_scenarios(tmp_path, seed):
    # verifies: REQ-MESH-07
    sc = _random_scenario(seed)
    py = Sim(sc).run()
    jv = _java(tmp_path, sc)
    assert py == jv, {k: (py.get(k), jv.get(k)) for k in set(py) | set(jv) if py.get(k) != jv.get(k)}
    assert py["sent"] > 0


def test_java_equals_python_on_constellation_failure_scenario(tmp_path):
    # verifies: REQ-MESH-07
    from mesh import experiments as E
    sc, _ = E.build(seconds=40, n_flows=10)
    node = E.busiest_transit(sc, until_us=20_000_000)
    sc = E.with_failure(sc, node, t_us=22_000_000, dur_us=10_000_000)
    py = Sim(sc).run()
    jv = _java(tmp_path, sc)
    assert py == jv and py["delivered"] > 0 and py["convergence_us"] > 0
