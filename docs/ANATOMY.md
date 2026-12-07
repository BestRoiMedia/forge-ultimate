# Forge Native Mathematical Anatomy Layer (`FANA 0.1`)

`forge_anatomy` (`forge anatomy ...` and standalone `forge_fana`) is Forge's 100% polygon-free, Apple Metal–accelerated semantic anatomy & garment layer implementing `specs/anatomy-v1/` (`SPEC.txt`, `FAMILIES.tsv`, `registry.fana`, and `references.tsv`).

- **Compile-Time Polygon-Free Guarantee**: `libforge_anatomy.a` links **zero** mesh/triangulation libraries (`triangles == 0`, `vertices == 0` across geometry evaluation, posing, diagnostic inspection, and native `AVFoundation` H.264 `.mp4` video capture).
- **Zero External Pipelines & Zero Automatic Paid Calls**: Native C++20/23 + Metal compute on macOS; no Python, no Blender, no Unreal/Unity, and `0` automatic paid API requests.

---

A coverage audit reports its verdict in `ok` and `valid`. A failed audit exits with a nonzero status and lists its missing evidence. Use `--require-full-body` to check whether the references support a full-body likeness.

## 1. Authoritative Coordinate System & Field Sign (`SPEC.txt` Wins)

1. **Right-Handed Metric World Frame (`SI: m, rad, s, kg, N, Pa`)**:
   - `+X`: Subject anatomical **LEFT** (`ear.L`, `hand.L`, `foot.L` lie on `+X`; `ear.R` lies on `-X`)
   - `+Y`: **UP** against gravity $\mathbf{g} = (0, -9.80665, 0)\,\text{m/s}^2$; ground support plane is $Y = 0$
   - `+Z`: **POSTERIOR** (occiput / spine dorsal / heels); neutral anterior gaze looks toward **`-Z`**
   - Every local frame transform $T_{AB} = (R_{AB}, t_{AB}) \in \mathrm{SE}(3)$ enforces $\|R^\top R - I\|_F < 10^{-3}$ and **$\det(R) = +1$**; negative-determinant mirror frames ($\det = -1$) are rejected with source-spanned diagnostics, and bilateral reflection uses `reflectFrameBilateralProper` ($\det = +1$).
2. **Signed Field & Clearance Convention**:
   - $d(\mathbf{x}) > 0$: **outside** tissue; $d(\mathbf{x}) = 0$: surface; $d(\mathbf{x}) < 0$: **inside** tissue.
   - Outward unit normal: $\mathbf{n}(\mathbf{x}) = \nabla d(\mathbf{x}) / \|\nabla d(\mathbf{x})\|$.
   - Exact clearance shell at distance $c > 0$:
     $$d_{\text{clear}}(\mathbf{x}) = d_{\text{body}}(\mathbf{x}) - c$$
     (`d_body + c` shrinks inward by $-c$ and is rejected by `G1`).
   - Every `FieldSample` tags `DistanceKind` (`exact_sdf`, `conservative_lower_bound` with certified Lipschitz upper bound $L \ge \|\nabla f\|$, or `raw_level_set`).

---

## 2. Registry & Evidence Provenance (`FANA_REGISTRY 0.1`)

- `parseFanaRegistry` parses all **1,312** declared feature slots (including the **206-bone** adult osteology blueprint, bilateral `.L.`/`.R.` pairs, `physical_owner` alias deduplication, and explicit `presence` states `present | absent_explicit | optional_uninstantiated`).
- All registry entries start `evidence = UNBOUND`. Parsing an unbound registry succeeds and preserves the `unboundSlots` list; instantiating a finished asset with unresolved mandatory bindings fails via `validateBindingsForInstantiation`.
- Reference coverage (`auditReferenceCoverage` on `references.tsv`) flags `rear_missing` when only frontal/profile/oblique views exist, rejects spoofed front-facing `"back"` cameras ($\mathbf{c}_z \le 0.35$), tags `back.png` as `inferred_generated_later` (proposed posterior completion), tags unmeasured full-body proportions as `design_prior`, and never decodes categorical atlas RGB colors as numerical normal/depth maps.

---

## 3. Versioned Executable Recipe Syntax (`FANA_RECIPE 0.1`)

`FANA_RECIPE 0.1` is defined separately from `.forge` mesh recipes so existing Forge commands remain untouched:

```fana
FANA_RECIPE 0.1;

subject samurai_warrior {
    registry "../../specs/anatomy-v1/registry.fana";
    references "../../specs/anatomy-v1/references.tsv";
    stature 1.75m;
    shoulder_breadth 43cm;
    waist_width 27.5cm;
    muscularity 0.66;
    jaw_width 118mm;
    absent [tooth.upper.L.8, tooth.upper.R.8, tooth.lower.L.8, tooth.lower.R.8];
}

preserve [head.identity, eye.canthi, cavity.oral_seam, ear.attachments];

solve {
    hold_out "three-quarter";
}

construct mandible_widen {
    delta_bigonial 8mm;
}

pose preset "chudan_guard"; # a_pose | chudan_guard | deep_crouch | iaijutsu_lunge

fit_garment kosode_gi {
    pattern "kimono_gi";    # kimono_gi | hakama | obi | sode_armor
    ease 14mm;
    thickness 2.2mm;
    clearance 3.0mm;
    sockets [socket.body.neck_collar, socket.L.wrist_cuff, socket.R.wrist_cuff];
}

measure lid_err lid_globe_clearance();
assert polygon_count() == 0;
assert digit_count() == 20;
assert nail_count() == 20;
assert lid_globe_clearance() <= 0.5mm;
assert muscle_volume_error() <= 0.005;
assert cloth_body_clearance() >= 2.0mm;

inspect {
    views [front, left_profile, three_quarter, back, top, under_jaw];
    modes [beauty, clay, normal, regions, uncertainty];
    crops [eyes, nose_lips, mouth_jaw, ear_L, hand_L, foot_L];
    out "out/samurai";
}

capture {
    sequence "samurai_stance_and_guard";
    duration 2.5s;
    sim_dt 8.333ms;
    fps 24;
    width 512;
    height 640;
    out "out/samurai/samurai_stance_and_guard.mp4";
}
```

---

## 4. CLI Usage

Both `forge anatomy <subcommand>` and standalone `forge_fana <subcommand>` expose the exact same interface:

```sh
./build/forge anatomy parse-registry specs/anatomy-v1/registry.fana --families specs/anatomy-v1/FAMILIES.tsv
./build/forge anatomy audit-coverage specs/anatomy-v1/references.tsv
./build/forge anatomy run examples/anatomy/samurai_head_g2.fana_recipe --out /tmp/fana-head
./build/forge anatomy run examples/anatomy/samurai_full_body_g5.fana_recipe --out /tmp/fana-body
./build/forge anatomy diff examples/anatomy/samurai_full_body_g5.fana_recipe examples/anatomy/samurai_jaw_edit_refit.fana_recipe
```

`anatomy diff` lists added, edited, and removed scene nodes in `changed_dag_nodes`. Subject parameters, joints, and garments contribute to the authored scene hash used by `run --cache DIR`. Changing only a measurement, assertion, or capture keeps that hash stable.

---

## 5. Verification Boundary & Known Scope Notes

- **Numeric Validity $\ne$ Final Visual Likeness Approval**: All `G0`–`G6` mathematical, topological, kinematic, volume-conservation ($\det(F) > 0$, $|\Delta V|/V_0 < 0.5\%$), CPU/GPU field parity ($\max |f_{\text{CPU}} - f_{\text{GPU}}| < 5\times 10^{-8}\,\text{m}$), held-out `three-quarter` silhouette IoU, and garment clearance gates execute in CTest (`anatomy_math_gates_g0_g5` and `anatomy_gpu_video_g1_g6`), while final sculpt likeness remains subject to direct human visual inspection of the clay/macro sheets.
- **Fine Pore / Wrinkle Micro-Texture**: Current `FANA 0.1` evaluates smooth analytic macro/meso craniofacial, auricular, ocular, digital, muscular, and garment fields directly in Metal without high-frequency image-projected pore displacement maps; full-body proportions are explicit `design_prior` parameters awaiting measured body reference sheets.
