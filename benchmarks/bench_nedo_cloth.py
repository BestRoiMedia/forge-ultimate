#!/usr/bin/env python3
"""
ForgeNeDO vs XPBD vs Pure DQS Skinning — Zero-Python C++20 Cloth Benchmark Harness.

Usage:
    python benchmarks/bench_nedo_cloth.py \
      --forge-bin build/forge-ultimate \
      --input character_rigged.glb \
      --weights models/forge_nedo_cloth_v1.safetensors \
      --out bench_nedo_out
"""
import argparse, json, subprocess
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Benchmark Skin vs XPBD vs ForgeNeDO cloth simulation")
    ap.add_argument("--forge-bin", required=True)
    ap.add_argument("--input", required=True, help="Rigged GLB with named cloth layers or _FORGE_SEMANTIC == 1")
    ap.add_argument("--weights", default="models/forge_nedo_cloth_v1.safetensors")
    ap.add_argument("--clip", default="combat", choices=["walk", "run", "combat"])
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for solver in ("skin", "xpbd", "nedo"):
        cmd = [
            args.forge_bin, "nedo-cloth", args.input, str(out / f"out_{solver}.glb"),
            "--solver", solver, "--clip", args.clip,
            "--frames", str(args.frames), "--iters", str(args.iters), "--no-baseline",
        ]
        if solver == "nedo":
            cmd += ["--weights", args.weights]
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        report[solver] = json.loads(p.stdout)
        pr = report[solver]["primary"]
        print(f"{solver:5s} | ER={pr['mean_energy_ratio']:.4f} | stretch_p99={pr['cloth_stretch_p99_max']:.3f} "
              f"| pen={pr['penetrations_before']}->{pr['penetrations_after']} | ms/frame={pr['ms_per_frame']:.1f}")
    (out / "nedo_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
