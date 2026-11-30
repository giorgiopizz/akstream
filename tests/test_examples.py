"""Every example of examples/ runs (on small inputs it makes itself) and ends without error; 08_remote.py needs network
access and runs only with AKSTREAM_TEST_NETWORK=1."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SCRIPTS = sorted(p.name for p in EXAMPLES.glob("[0-9][0-9]_*.py")) if EXAMPLES.is_dir() else []
NEEDS = {"06_snapshot.py": ["pyarrow"], "07_external.py": ["correctionlib"]}


@pytest.fixture(scope="module")
def outdir(tmp_path_factory):
    return tmp_path_factory.mktemp("examples")


@pytest.mark.skipif(not SCRIPTS, reason="no examples directory")
@pytest.mark.parametrize("script", SCRIPTS)
def test_example(script, outdir):
    if script == "08_remote.py" and os.environ.get("AKSTREAM_TEST_NETWORK") != "1":
        pytest.skip("network: set AKSTREAM_TEST_NETWORK=1")
    for module in NEEDS.get(script, []):
        pytest.importorskip(module)
    workers = "2" if script in ("01_quickstart.py", "03_systematics.py", "06_snapshot.py") else "1"
    out = subprocess.run([sys.executable, str(EXAMPLES / script), "--outdir", str(outdir), "--events", "20000",
                          "--workers", workers], cwd=EXAMPLES, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
