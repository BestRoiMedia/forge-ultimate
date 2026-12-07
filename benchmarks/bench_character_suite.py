#!/usr/bin/env python3
"""
Forge Ultimate — Independent Character Rigging, Surface Integrity & Engine Export Benchmark

Evaluates `forge-ultimate` across either:
  --mode clean : upright full-body humanoids from a permissive (CC0 / CC-BY) glTF catalog
  --mode messy : unfiltered stress cohort (non-manifold meshes + wild shapes/creatures + random draws)

All input rigs/skins are stripped prior to evaluation so `auto-rig-refine` operates on raw
unrigged geometry. Requires only Python 3.9+ standard library (optional Pillow for grid renders).
"""
import argparse, json, math, os, random, shutil, statistics, struct, subprocess, time
from pathlib import Path


def run_gltf_validator(validator_bin, glb_path):
    """Run official Khronos gltf_validator on a .glb file if available."""
    if not validator_bin or not os.path.exists(glb_path):
        return None
    try:
        p = subprocess.run([validator_bin, "-o", str(glb_path)],
                           capture_output=True, text=True, timeout=60)
        rep = json.loads(p.stdout)
        issues = rep.get("issues", {})
        num_err = int(issues.get("numErrors", 0))
        num_warn = int(issues.get("numWarnings", 0))
        return {
            "valid": (p.returncode == 0 and num_err == 0),
            "errors": num_err,
            "warnings": num_warn,
            "version": rep.get("validatorVersion", ""),
        }
    except Exception as ex:
        return {"valid": False, "errors": -1, "warnings": 0, "error": str(ex)}


def read_glb_json(path):
    try:
        with open(path, "rb") as f:
            hdr = f.read(20)
            if len(hdr) < 20 or hdr[:4] != b"glTF":
                return None
            jlen = struct.unpack("<I", hdr[12:16])[0]
            return json.loads(f.read(jlen).decode("utf-8"))
    except Exception:
        return None


def strip_rig_glb(src_path, dst_path):
    with open(src_path, "rb") as f:
        data = f.read()
    jlen = struct.unpack("<I", data[12:16])[0]
    j = json.loads(data[20:20 + jlen].decode("utf-8"))
    bin_chunk = data[20 + jlen:]
    j.pop("skins", None)
    j.pop("animations", None)
    for m in j.get("meshes", []):
        for pr in m.get("primitives", []):
            attrs = pr.get("attributes", {})
            for k in list(attrs.keys()):
                if k.startswith("JOINTS_") or k.startswith("WEIGHTS_"):
                    del attrs[k]
    for nd in j.get("nodes", []):
        nd.pop("skin", None)
    jb = json.dumps(j, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4 != 0:
        jb += b" "
    total_len = 12 + 8 + len(jb) + len(bin_chunk)
    with open(dst_path, "wb") as f:
        f.write(b"glTF")
        f.write(struct.pack("<III", 2, total_len, len(jb)))
        f.write(b"JSON")
        f.write(jb)
        f.write(bin_chunk)


def main():
    ap = argparse.ArgumentParser(description="Independent character rigging & integrity benchmark")
    ap.add_argument("--forge-bin", required=True, help="Path to forge-ultimate executable")
    ap.add_argument("--catalog", required=True, help="JSON catalog of permissive-license .glb assets")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--count", type=int, default=30, help="Number of assets to evaluate")
    ap.add_argument("--mode", choices=["clean", "messy"], default="messy")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gltf-validator", default=None, help="Path to Khronos gltf_validator binary (auto-detected on PATH)")
    ap.add_argument("--no-gltf-validator", action="store_true", help="Disable Khronos gltf_validator check")
    args = ap.parse_args()

    validator_bin = None if args.no_gltf_validator else (args.gltf_validator or shutil.which("gltf_validator"))
    if validator_bin:
        print(f"[Khronos glTF-Validator] Enabled: {validator_bin}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cat = json.load(open(args.catalog, encoding="utf-8"))
    rows = cat if isinstance(cat, list) else cat.get("assets", cat.get("items", []))
    rng = random.Random(args.seed)

    pool = [r for r in rows if r.get("path", "").lower().endswith(".glb") and os.path.exists(r["path"])]
    if args.mode == "clean":
        pool = [r for r in pool if r.get("nm_edges", 0) == 0 and 400 <= r.get("faces", 0) <= 45000]
    else:
        pool = [r for r in pool if 400 <= r.get("faces", 0) <= 45000]
    rng.shuffle(pool)
    cohort = pool[:args.count]

    results, t0 = [], time.time()
    for idx, r in enumerate(cohort):
        uid = r.get("uid", f"asset_{idx:03d}")
        cdir = out_dir / f"{idx:02d}_{uid[:8]}"
        cdir.mkdir(exist_ok=True)
        unrigged, rigged = cdir / "unrigged.glb", cdir / "autorigged.glb"
        row = {"idx": idx, "uid": uid, "mode": args.mode, "faces": r.get("faces"), "nm_edges_input": r.get("nm_edges", 0)}
        try:
            strip_rig_glb(r["path"], unrigged)
            p1 = subprocess.run([args.forge_bin, "auto-rig-refine", str(unrigged), str(rigged)],
                                capture_output=True, text=True, timeout=180)
            if p1.returncode != 0 or not p1.stdout.strip().startswith("{"):
                row["crashed"] = True
                results.append(row)
                continue
            r1 = json.loads(p1.stdout)
            ar = r1.get("auto_rig", {})
            rf = r1.get("articulation_refine", {})
            ig = rf.get("integrity_gate", {}) if isinstance(rf, dict) else {}
            an = r1.get("animation_audit_after", {})
            an_sum = an.get("summary", {})
            row.update({
                "crashed": False,
                "template": ar.get("template"),
                "digits_per_hand": ar.get("detected_digits_per_hand", 0),
                "tail_joints": ar.get("tail_joints", 0),
                "gates_passed": bool(rf.get("gate_passed", False)),
                "new_holes": ig.get("new_holes", 0),
                "new_fragments": ig.get("new_fragments", 0),
                "anim_ok": bool(an.get("ok", False)),
                "area_drift_pct": an_sum.get("max_surface_area_drift_pct"),
                "flipped_pct": an_sum.get("max_flipped_face_pct"),
            })
            p2 = subprocess.run([args.forge_bin, "engine-export", str(rigged), str(cdir / "engine"), "--target", "both"],
                                capture_output=True, text=True, timeout=180)
            if p2.returncode == 0 and p2.stdout.strip().startswith("{"):
                r2 = json.loads(p2.stdout)
                row["unity_ok"] = bool(r2.get("unity", {}).get("ok", False))
                row["unreal_ok"] = bool(r2.get("unreal", {}).get("ok", False))
            if validator_bin:
                kv = run_gltf_validator(validator_bin, rigged)
                if kv:
                    row["khronos_valid"] = kv["valid"]
                    row["khronos_errors"] = kv["errors"]
                    row["khronos_warnings"] = kv["warnings"]
            print(f"[{idx+1:2d}/{len(cohort)}] {uid[:8]} gates={row['gates_passed']} anim={row['anim_ok']} area={row['area_drift_pct']}% khronos={row.get('khronos_valid', 'n/a')}", flush=True)
        except Exception as ex:
            row["crashed"] = True
            row["error"] = str(ex)
        results.append(row)

    ok = [r for r in results if not r.get("crashed")]
    areas = [r["area_drift_pct"] for r in ok if isinstance(r.get("area_drift_pct"), (int, float))]
    khronos_checked = [r for r in ok if "khronos_valid" in r]
    summary = {
        "mode": args.mode,
        "tested": len(results),
        "completed_no_crash": len(ok),
        "surface_gates_passed": sum(1 for r in ok if r.get("gates_passed")),
        "zero_new_holes": sum(1 for r in ok if r.get("new_holes", 1) == 0),
        "anim_all_ok": sum(1 for r in ok if r.get("anim_ok")),
        "unity_ok": sum(1 for r in ok if r.get("unity_ok")),
        "unreal_ok": sum(1 for r in ok if r.get("unreal_ok")),
        "khronos_checked": len(khronos_checked),
        "khronos_valid": sum(1 for r in khronos_checked if r.get("khronos_valid")),
        "median_area_drift_pct": round(statistics.median(areas), 3) if areas else None,
        "elapsed_seconds": round(time.time() - t0, 1),
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
