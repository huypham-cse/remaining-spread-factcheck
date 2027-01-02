"""Recreate the numeric LaTeX fragments in a separate directory from aggregate results."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def build(out):
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new directory: {out}")
    out.mkdir(parents=True)
    for d in ("results", "submission/results"):
        shutil.copytree(ROOT / d, out / d, ignore=shutil.ignore_patterns("*.npz", "*.pkl"))
    for d in ("code", "paper", "submission/code"):
        (out / d).mkdir(parents=True)
        for p in (ROOT / d).glob("*.py"):
            shutil.copyfile(p, out / d / p.name)
    dest = out / "submission/paper"
    dest.mkdir()
    for sc in ("paper/prepare_tables.py", "paper/prepare_decomposition.py",
               "paper/prepare_supp_decomposition.py", "paper/prepare_main_tables.py"):
        subprocess.run([sys.executable, "-X", "utf8", sc], cwd=out, check=True)
    for name in ("numbers.tex", "decomposition.tex"):
        shutil.copyfile(out / "paper" / name, dest / name)
    for version in ("v12", "v15"):
        for part in ("numbers", "supp"):
            sc = f"submission/code/make_{part}_{version}.py"
            subprocess.run([sys.executable, "-X", "utf8", sc], cwd=out, check=True)
    print("Historical fragments and policy export:", out / "paper")
    print("Numerical macros and analysis fragments:", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
