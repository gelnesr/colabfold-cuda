"""Check one-pass layer exports against separate cf-plm calls on the same GPU."""
import argparse
import filecmp
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

LAYERS = {"esmc-300m": 30, "esmc-600m": 36, "esmc-6b": 80, "esm2-3b": 36}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=LAYERS)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    exe = Path(__file__).resolve().parents[1] / "cf-plm"
    cli = [exe, f"--model={args.model}", f"--weights={args.weights.resolve()}"]
    last = LAYERS[args.model]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        # Replay must keep earlier states across capture, growth and a return to the initial length.
        with (work / "in.fa").open("w") as f:
            for i, n in enumerate([15] * 4 + [223] * 3 + [15] * 3):
                print(f">r{i}", ("ACDEFGHIKLMNPQRSTVWY" * 12)[i:i+n], sep="\n", file=f)
        for bad in ("", ",1", "0,", "0,,2", "1,1", f"{last},-1", f"0,{last+1}", f"-{last+2}", "1,x"):
            r = subprocess.run([*cli, "--fasta=in.fa", f"--layer={bad}"], cwd=work, capture_output=True)
            assert r.returncode and b"layer" in r.stderr, bad
        repeated = subprocess.run([*cli, "--sequence=ACD", "--layer=0", "--layer=12"], cwd=work, capture_output=True)
        assert repeated.returncode and b"--layer" in repeated.stderr
        for k in (0, 12, last):
            subprocess.run([*cli, "--fasta=in.fa", f"--layer={k}", f"--out=s{k}"], cwd=work, check=True)
        for graph in ([False] if args.model == "esm2-3b" else [False, True]):
            for layers, expected in (("12,0", [0, 12]), ("-1,0,12", [0, 12, last])):
                prefix = f"m{int(graph)}_{len(expected)}"
                cmd = [*cli, "--fasta=in.fa", f"--layer={layers}", f"--out={prefix}"]
                if graph:
                    cmd.append("--graph")
                run = subprocess.run(cmd, cwd=work, check=True, capture_output=True)
                if graph:
                    assert run.stderr.count(b"replaying ESM-C") == 3
                for k in expected:
                    a, b = work / f"s{k}_embeddings.npy", work / f"{prefix}_layer_{k}_embeddings.npy"
                    assert filecmp.cmp(a, b, shallow=False), (layers, graph, k)
                for suffix in ("ids.txt", "offsets.npy"):
                    assert filecmp.cmp(work / f"s0_{suffix}", work / f"{prefix}_{suffix}", shallow=False)
                assert len(list(work.glob(f"{prefix}_*"))) == len(expected) + 2


if __name__ == "__main__":
    main()
