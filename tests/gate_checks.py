"""Capture one successful and one deliberately failing release-gate run."""
from __future__ import annotations
import subprocess, sys, tempfile
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
cmd=[sys.executable,"-m","mlops.pipeline_gates"]
passed=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True)
print("PASSING RELEASE GATES (exit 0)")
print(passed.stdout,end="")
assert passed.returncode==0,passed.stdout+passed.stderr
train=pd.read_csv(ROOT/"data/train.csv",keep_default_na=False,na_values=[""])
train["items"]=1
with tempfile.TemporaryDirectory(prefix="partE_gate_") as temp:
    broken=Path(temp)/"train_constant.csv";train.to_csv(broken,index=False)
    failed=subprocess.run(cmd+["--train-path",str(broken)],cwd=ROOT,text=True,capture_output=True)
    print(f"\nDELIBERATELY FAILING RELEASE GATES (exit {failed.returncode})")
    print(failed.stdout,end="")
    assert failed.returncode!=0 and "constant transformed feature(s)" in failed.stdout
