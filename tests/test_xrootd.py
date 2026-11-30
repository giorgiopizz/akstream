"""root:// through the XRootD client of the xrootd package (akstream._xrootd5 / _xrootd6, not linked to it), against a
local xrootd server: the same values as the local file (also in spawned workers and with a variation), replicas,
errors, the client the loader picks and the AKSTREAM_XRDCL override."""
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import awkward as ak
import numpy as np
import pytest

import akstream as aks
import akstream.root as aroot
from conftest import write_tree

pytest.importorskip("pyxrootd.client")
XROOTD = shutil.which("xrootd")
pytestmark = pytest.mark.skipif(XROOTD is None, reason="no xrootd server executable")


def _free_port():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    """(root:// URL, local path) of a NanoAOD-like file served by a local xrootd server."""
    d = tempfile.mkdtemp(prefix="aks_xrd_")
    os.chmod(d, 0o755)  # world-readable: run as root, the server drops to nobody
    path = str(write_tree(os.path.join(d, "events.root"), 20_000))
    os.chmod(path, 0o644)
    port = _free_port()
    # the server's output goes to a file opened here: as root it drops to nobody, which could not open one in `d`
    log = tempfile.TemporaryFile()
    cmd = [XROOTD, "-p", str(port)] + (["-R", "nobody"] if os.geteuid() == 0 else []) + [d]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        try:
            socket.create_connection(("localhost", port), timeout=0.5).close()
            break
        except OSError:
            if proc.poll() is not None or time.time() - t0 > 20:
                proc.kill()
                shutil.rmtree(d, ignore_errors=True)
                log.seek(0)
                pytest.skip(f"the xrootd server did not start ({' '.join(cmd)}): {log.read()[-500:]!r}")
            time.sleep(0.2)
    yield f"root://localhost:{port}/{path}", path
    proc.terminate()
    proc.wait(10)
    log.close()
    shutil.rmtree(d, ignore_errors=True)


def test_same_values_as_the_local_file(server):
    url, local = server
    loc, rem = aks.root.open(local)["Events"], aks.root.open(url)["Events"]
    assert rem.num_entries == loc.num_entries == 20_000
    a, b = loc.arrays(loc.keys()), rem.arrays(rem.keys())
    assert set(a) == set(b)
    for k in a:
        assert ak.array_equal(a[k], b[k]), k


@pytest.mark.parametrize("workers", [1, 2])
def test_compute(server, workers):
    url, local = server

    def book(files):
        df = aks.read_root(files, step=3000)
        df.vary("Jet_pt", up="Jet_pt_jes_up", down="Jet_pt_jes_down", name="jes")
        df["ht"] = aks.sum(df.Jet.pt[df.Jet.pt > 30], axis=1)
        return aks.varied(df[df.mll > 90].hist("ht", bins=20, range=(0, 400), weight="genWeight"))

    want, got = aks.compute(book(local), workers=workers)[0], aks.compute(book(url), workers=workers)[0]
    assert set(got) == {"nominal", "jes:up", "jes:down"}
    for k in want:  # the workers' partial sums can merge in another order
        np.testing.assert_allclose(got[k].values(), want[k].values(), rtol=1e-12)


def test_replicas(server):
    url, local = server
    missing = url.replace("events.root", "missing.root")
    dead = re.sub(r":\d+/", f":{_free_port()}/", url)  # no server on that port
    want = aks.read_root(local, step=5000).hist("mll", bins=10, range=(70, 150)).value.values()
    t0 = time.time()
    got = aks.read_root([[missing, dead, url]], step=5000, timeout=2).hist("mll", bins=10, range=(70, 150))
    np.testing.assert_array_equal(got.value.values(), want)
    assert time.time() - t0 < 60


def test_missing_file(server):
    url, _ = server
    with pytest.raises(OSError, match="missing.root"):
        aks.root.open(url.replace("events.root", "missing.root"))


def test_the_loaded_client(server):
    url, _ = server
    aks.root.open(url).close()
    path = aroot._loaded_xrdcl()
    assert path is not None
    major = aroot._XRDCL_MAJOR[re.match(r"libXrdCl\.so\.(\d+)", os.path.basename(path)).group(1)]
    assert f"akstream._xrootd{major}" in sys.modules
    assert f"akstream._xrootd{11 - major}" not in sys.modules  # the other major version is never imported


def test_exit_after_the_bindings_finalize(server):
    """XRootD.client's atexit handler stops the client's threads before Python frees a file kept to the end: closing
    it then must not wait for a reply (it hung forever with a synchronous Close)."""
    url, _ = server
    code = (f"import XRootD.client, akstream as aks\n"
            f"f = aks.root.open({url!r})\n"
            f"t = f['Events']\n"
            f"print(t.num_entries)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == "20000", out.stderr


def test_many_opens_and_closes(server):
    url, _ = server
    for _ in range(200):  # each close is answered asynchronously and frees its handle
        with aks.root.open(url) as f:
            assert f["Events"].num_entries == 20_000


def _open_in_a_new_process(url, xrdcl):
    code = f"import akstream as aks; print(aks.root.open({url!r})['Events'].num_entries)"
    env = dict(os.environ, AKSTREAM_XRDCL=xrdcl)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)


def test_override(server):
    url, _ = server
    aks.root.open(url).close()
    real = _open_in_a_new_process(url, aroot._loaded_xrdcl())  # the client the xrootd package loaded, by path
    assert real.returncode == 0 and real.stdout.strip() == "20000", real.stderr
    bad = _open_in_a_new_process(url, "/nonexistent/libXrdCl.so.6")
    assert bad.returncode != 0 and "AKSTREAM_XRDCL=/nonexistent/libXrdCl.so.6" in bad.stderr
