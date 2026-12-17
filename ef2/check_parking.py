"""Compare EF2 cold and served outputs across tower parking on a 12 GB GPU."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from check_inference import BIN, SEQ


def run(work, lengths, extra, *, direct=False, parking=False):
    sequences = [f"--sequence={(SEQ * (1 + n // len(SEQ)))[:n]}" for n in lengths]
    if direct:
        args = ["--out=fold0.pdb", sequences[0]]
    else:
        (work / "jobs").write_text("".join(f"fold{i}.pdb {seq}\n" for i, seq in enumerate(sequences)))
        args = ["--batch=jobs"]
    result = subprocess.run([BIN, "--model=ef2-fast-600m", "--passes=1", "--steps=4", "--seed=7",
                             "--mem", *args, *extra], cwd=work, capture_output=True, text=True, check=True)
    if parking:
        assert "tower parked off the device" in result.stdout, "increase --pressure to exercise parking"
        assert "tower back on the device" in result.stdout
    return [tuple(hashlib.sha256((work / f"fold{i}{suffix}").read_bytes()).digest()
                  for suffix in (".pdb", "_confidences.json", "_summary_confidences.json"))
            for i in range(len(lengths))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pressure", type=int, default=1850)
    parser.add_argument("--boundary", nargs=2, type=int, default=[725, 737])
    args = parser.parse_args()
    lengths = [len(SEQ), *args.boundary]
    with TemporaryDirectory() as tmp:
        for extra in ([], ["--no-fp8"]):
            cold = [run(Path(tmp), [n], extra, direct=True)[0] for n in lengths]
            assert [run(Path(tmp), [n], extra)[0] for n in lengths] == cold, extra
            assert run(Path(tmp), lengths, extra) == cold, extra
            for n, expected in zip(lengths, cold):
                assert run(Path(tmp), [len(SEQ), args.pressure, n], extra, parking=True)[-1] == expected, (n, extra)
            print("EF2 parking checks passed", extra, flush=True)
