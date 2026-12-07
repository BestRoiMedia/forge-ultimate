# Training the pose model

These scripts run on the Windows GPU machine, outside Forge. They build a pose set and train
the network that `animate(..., model: "x.fpm")` loads. Forge itself only reads the finished
`.fpm` file.

## What may be used

Train only on motion whose licence allows it. `models/pose-open.fpm` uses the CMU Graphics
Lab Motion Capture Database (usable in commercial products; the data may not be resold)
and 100STYLE (CC BY 4.0). Credits are in `models/NOTICE.md`; keep them with the model.
The animation packs bought on Fab are listed "Allows usage with AI: No", so they are not
used, directly or after re-creation. `dump_poses.py` and `run_all.ps1` read poses out of
Unreal projects and are kept for motion that Mitch records himself or has permission for.

## From BVH (CMU, 100STYLE)

1. Put the files under `<MOCAP_ROOT>\open\bvh\<set>\`.
2. `build_dataset_bvh.py <MOCAP_ROOT>\open` writes `dataset.npz`.
3. `train_pose.py <MOCAP_ROOT>\open 60` writes `pose_model.fpm`, its report and its
   check file. Copy all three into `models/`. A third argument limits training to some
   sets (`cmu` or `cmu,style100`) while still testing on all, and a fourth names the output,
   so two candidates can be compared on the same held-out clips.

## From Unreal projects

1. `run_all.ps1` starts Unreal once per project and runs `dump_poses.py` in it. That script
   reads every humanoid AnimSequence's bone poses at 15 fps into `<MOCAP_ROOT>\poses`.
   It never saves or changes an asset. A clip that hangs the editor is recorded as `hung`
   and skipped on the automatic restart. The vault packs are reached through directory
   links in the scratch project `<MOCAP_ROOT>\VaultExport`.
2. `build_dataset.py` turns the dumps into `dataset.npz`: 20 joint positions per frame in
   the character's own frame, in leg lengths, with duplicates and additive clips removed.
3. `train_pose.py` trains the completion network on the GPU and writes `pose_model.fpm`,
   `pose_model.report.json` (held-out error per input set) and `pose_model.check.json`
   (reference outputs for checking the C++ forward pass).

Run steps 2 and 3 with ComfyUI's Python (`<PC_AI_ROOT>\ComfyUI_windows_portable\python_embeded`),
which has PyTorch with CUDA. Only one GPU job at a time on that machine.

The pose set and the dumps stay on the PC. They are derived from licensed animation and
are not copied into this repository.
