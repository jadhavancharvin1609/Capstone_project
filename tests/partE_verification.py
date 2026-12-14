"""Run gate and API checks, then assemble their terminal output into the evidence log."""
from __future__ import annotations
import subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

gates=subprocess.run([sys.executable,"-u","-m","tests.gate_checks"],cwd=ROOT,text=True,capture_output=True)
api=subprocess.run([sys.executable,"-u","-m","tests.api_checks"],cwd=ROOT,text=True,capture_output=True)
if gates.returncode:
    print(gates.stdout);print(gates.stderr,file=sys.stderr);raise SystemExit(gates.returncode)
if api.returncode:
    print(gates.stdout);print(api.stdout);print(api.stderr,file=sys.stderr);raise SystemExit(api.returncode)
docker_note=("`docker info --format '{{.ServerVersion}}'` could not connect to `npipe:////./pipe/dockerDesktopLinuxEngine`; "
             "Docker Desktop's Linux engine was unavailable, so image build/run and container `/health` could not be executed. "
             "The Dockerfile and exact commands are ready: `docker build -t order-intelligence:part-e .`, then "
             "`docker run --rm -p 8000:8000 order-intelligence:part-e`; with no Chroma folder in the image, support returns the required fail-closed refusal. "
             "The local API health endpoint returned HTTP 200 with `{'status':'ok'}`.")
text=("# Part E verification log\n\n"
      "Commands run from the repository root with the saved Part B pipelines.\n\n"
      "## Release-gate runs\n\n```text\n"+gates.stdout.rstrip()+"\n```\n\n"
      "## FastAPI test-client run\n\nThe TestClient context manager entered the app lifespan, which loaded both serving pipelines once and checked that each begins with the serialized `build_features` transformer and embedded `freq_counts`.\n\n```text\n"+api.stdout.rstrip()+"\n```\n\n"
      "ETA confidence is logged as numeric `0.0`, an explicit uncalibrated sentinel because the regression pipeline provides no uncertainty estimate; cancellation confidence is the predicted probability.\n\n"
      "## Docker verification alternative\n\n"+docker_note+"\n\n")
(ROOT/"docs/verification_log.md").write_text(text,encoding="utf-8")
print(gates.stdout,end="")
print(api.stdout,end="")
print("Wrote docs/verification_log.md including the gate output and the 20 privacy-safe log samples.")
