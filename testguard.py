"""Tests write to results/ and data/, and they delete both at the end. Importing this module first keeps the real
results/ safe: it copies it aside once and puts it back when the test process exits, pass or fail."""
import atexit, pathlib, shutil
ROOT = pathlib.Path(__file__).parent
RES, BAK = ROOT / "results", ROOT / ".results-before-tests"
if BAK.exists():                      # a previous test run died before it could restore
    shutil.rmtree(RES, ignore_errors=True); shutil.move(str(BAK), str(RES))
if RES.exists():
    shutil.copytree(RES, BAK)

@atexit.register
def _restore():
    if BAK.exists():
        shutil.rmtree(RES, ignore_errors=True); shutil.move(str(BAK), str(RES))
