"""Check primary and per-sample chain IDs with a local cf-af3 bundle."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--model", default="af3")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    job = json.loads((root / "fixtures/bioemu2/6mrr.json").read_text())
    job["sequences"][0]["protein"]["id"] = "X"
    for extra in ([], ["--prepared=prepared.json"]):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "job.json").write_text(json.dumps(job))
            subprocess.run([root / "cf-af3", f"--model={args.model}", f"--weights={args.bundle.resolve()}",
                            "--job=job.json", "--out=fold.cif", "--samples=2", "--recycles=1", "--steps=8",
                            *extra], cwd=work, check=True)
            for stem in ("fold", "fold_sample0", "fold_sample1"):
                detail = json.loads((work / f"{stem}_confidences.json").read_text())
                summary = json.loads((work / f"{stem}_summary_confidences.json").read_text())
                assert set(detail["atom_chain_ids"]) == set(detail["token_chain_ids"]) == {"X"}, stem
                assert summary["chain_ids"] == ["X"], stem
                lines = (work / f"{stem}.cif").read_text().splitlines()
                fields = [line for line in lines if line.startswith("_atom_site.")]
                col = fields.index("_atom_site.label_asym_id")
                assert {line.split()[col] for line in lines if "ATOM" in line.split()} == {"X"}, stem


if __name__ == "__main__":
    main()
