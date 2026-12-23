"""Build a portable Demo v2 data bundle without running training."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import torch

from demo.benchmark_export import export_benchmark
from demo.case_export import export_cases
from demo.contract import ROOT, RUN, Sources, encode
from demo.toys import teaching_examples


def build():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sources = Sources()
    fingerprint, dataset, graph, pairs, quick = export_cases(
        ROOT / "data", ROOT / "demo/quick_runs" / RUN, sources)
    benchmark = export_benchmark(ROOT / "results", sources)
    commit = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "--short", "HEAD"],
                            cwd=ROOT, text=True, capture_output=True, check=False)
    sources.add(ROOT / "demo/demo.ipynb")
    return dict(schemaVersion=1,
                provenance=dict(buildCommit=commit.stdout.strip() or None, splitFingerprint=fingerprint,
                                quickRunId=RUN, sources=list(sources.records.values())),
                dataset=dataset, graph=graph, quick=quick, pairs=pairs,
                cases=[dict(id="shared", pairKeys=["AB", "AC"], selection="原 Notebook 的共同鄰居案例"),
                       dict(id="disagreement", pairKeys=["AB", "AE"],
                            selection="固定 A–B，取第一列含 A 且兩個學習模型排序分歧的驗證負樣本")],
                toys=teaching_examples(), benchmark=benchmark)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick-run", choices=[RUN], default=RUN)
    parser.add_argument("--out", type=Path, default=ROOT / "demo/web/assets/demo.v1.json")
    args = parser.parse_args()
    output = encode(build())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(output.encode("utf-8"))
        os.replace(temporary, args.out)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{args.out} ({len(output.encode('utf-8')):,} bytes)")


if __name__ == "__main__":
    main()
