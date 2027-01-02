"""Rerun the historical S10 synthetic coverage study in a fresh output directory."""
from pathlib import Path
import argparse
import hashlib
import json
import acceptance_inference_v2 as study


def check(out):
    script = Path(study.__file__).resolve()
    source = script.parents[1] / "results/acceptance-v2/inference/simulation_summary.json"
    archive = json.loads(source.read_bytes())
    digest = hashlib.sha256(script.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != archive["binding"]["script_sha256"]:
        raise ValueError("The simulation code differs from the archived script.")
    out.mkdir(parents=True, exist_ok=False)
    study.OUT = out
    # This runner verifies the script, not the original protocol file.
    binding = {"script_sha256": digest, "seed": study.SEED, "protocol_verified": False}
    results = [study.run_scenario(name, mode, 200, 399, binding)
               for name in study.SCENARIOS for mode in ("fixed_design", "redrawn_design")]
    if results != archive["results"]:
        raise ValueError("Numerical output differs from the archive. Inspect the run files.")
    print("All 14 synthetic configurations match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    check(parser.parse_args().output.resolve())
