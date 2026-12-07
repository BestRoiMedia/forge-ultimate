"""Read every humanoid AnimSequence in this project and write its bone poses.
Read-only for the project's assets. Output: <OUT>/<tag>.bin (float32 [frames, bones, 7] per clip:
local translation xyz in cm, rotation xyzw) and <OUT>/<tag>.jsonl (one record per clip)."""
import unreal, json, os, time, traceback
from array import array
OUT = os.environ.get('MOCAP_OUT', os.path.join(os.environ.get('PC_MOCAP_ROOT', '.'), 'poses'))
TAG = os.environ.get('MOCAP_TAG', 'vault')
RATE = 15.0
L = unreal.AnimationLibrary
UE = {'pelvis': 'pelvis', 'chest': ['spine_05', 'spine_04', 'spine_03', 'spine_02'], 'neck': ['neck_01', 'neck'], 'head': 'head',
      'clavicle': 'clavicle_%s', 'upperarm': 'upperarm_%s', 'lowerarm': 'lowerarm_%s', 'hand': 'hand_%s',
      'thigh': 'thigh_%s', 'calf': 'calf_%s', 'foot': 'foot_%s', 'ball': 'ball_%s'}
MX = {'pelvis': 'Hips', 'chest': ['Spine2', 'Spine1'], 'neck': ['Neck'], 'head': 'Head',
      'clavicle': '%sShoulder', 'upperarm': '%sArm', 'lowerarm': '%sForeArm', 'hand': '%sHand',
      'thigh': '%sUpLeg', 'calf': '%sLeg', 'foot': '%sFoot', 'ball': '%sToeBase'}

def resolve(anim):
    """Canonical joint name -> bone name in this skeleton, or None if it is not a humanoid."""
    for table, sides, prefixes in ((UE, ('l', 'r'), ('',)), (MX, ('Left', 'Right'), ('', 'mixamorig:', 'mixamorig_'))):
        for prefix in prefixes:
            ex = lambda n: L.does_bone_name_exist(anim, prefix + n)
            if not ex(table['pelvis']) or not ex(table['head']):
                continue
            out = {'pelvis': prefix + table['pelvis'], 'head': prefix + table['head']}
            ok = True
            for key in ('chest', 'neck'):
                found = [n for n in table[key] if ex(n)]
                if found: out[key] = prefix + found[0]
                elif key == 'chest': ok = False
            for i, side in enumerate(sides):
                tag = 'lr'[i]
                for key in ('clavicle', 'upperarm', 'lowerarm', 'hand', 'thigh', 'calf', 'foot', 'ball'):
                    name = table[key] % side
                    if ex(name): out[key + '_' + tag] = prefix + name
                    elif key not in ('clavicle', 'ball'): ok = False
            if ok:
                return out
    return None

def main():
    os.makedirs(OUT, exist_ok=True)
    index_path = os.path.join(OUT, TAG + '.jsonl'); bin_path = os.path.join(OUT, TAG + '.bin')
    done = set()
    if os.path.exists(index_path):
        for line in open(index_path):
            try: done.add(json.loads(line)['path'])
            except Exception: pass
    # A clip that hung the editor last time is recorded and skipped.
    current_path = os.path.join(OUT, TAG + '.current.txt')
    if os.path.exists(current_path):
        stuck = open(current_path).read().strip()
        if stuck and stuck not in done:
            open(index_path, 'a').write(json.dumps({'path': stuck, 'status': 'hung'}) + '\n'); done.add(stuck)
        os.remove(current_path)
    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    reg.search_all_assets(True)
    flt = unreal.ARFilter(class_paths=[unreal.TopLevelAssetPath('/Script/Engine', 'AnimSequence')], package_paths=['/Game'], recursive_paths=True)
    assets = sorted(str(a.package_name) for a in reg.get_assets(flt))
    status = {'tag': TAG, 'total': len(assets), 'done': 0, 'humanoid': 0, 'skipped': 0, 'failed': 0, 'started': time.time()}
    index = open(index_path, 'a'); data = open(bin_path, 'ab')
    for n, path in enumerate(assets):
        status['done'] = n + 1
        if path in done:
            continue
        rec = {'path': path}
        open(current_path, 'w').write(path)
        try:
            anim = unreal.load_asset(path)
            frames = L.get_num_frames(anim); length = anim.get_play_length()
            sk = anim.get_skeleton()
            rec.update(skeleton=sk.get_path_name() if sk else '', length=length, native_frames=frames)
            joints = resolve(anim) if frames >= 2 and length > 0 else None
            if not joints:
                rec['status'] = 'not_humanoid'; status['skipped'] += 1
            else:
                bones, parents = [], []
                def add(name):
                    if name in bones: return bones.index(name)
                    chain = [str(b) for b in L.find_bone_path_to_root(anim, name)]  # bone ... root
                    parent = add(chain[1]) if len(chain) > 1 else -1
                    bones.append(name); parents.append(parent)
                    return len(bones) - 1
                for bone in joints.values(): add(bone)
                native = (frames - 1) / length if length > 0 else 30.0
                step = max(1, int(round(native / RATE)))
                picks = list(range(0, frames, step))
                buf = array('f')
                for f in picks:
                    for t in L.get_bone_poses_for_frame(anim, bones, f, False, None):
                        p = t.translation; q = t.rotation
                        buf.extend((p.x, p.y, p.z, q.x, q.y, q.z, q.w))
                rec.update(status='ok', joints=joints, bones=bones, parents=parents, frames=len(picks),
                           fps=native / step, offset=data.tell(), additive=str(anim.get_editor_property('additive_anim_type')))
                buf.tofile(data); data.flush(); status['humanoid'] += 1
        except Exception:
            rec['status'] = 'failed'; rec['error'] = traceback.format_exc()[-400:]; status['failed'] += 1
        index.write(json.dumps(rec) + '\n'); index.flush()
        if n % 50 == 0:
            status['elapsed'] = time.time() - status['started']
            open(os.path.join(OUT, TAG + '.status.json'), 'w').write(json.dumps(status))
        if n % 300 == 299:
            unreal.SystemLibrary.collect_garbage()
    if os.path.exists(current_path): os.remove(current_path)
    status['elapsed'] = time.time() - status['started']; status['finished'] = True
    open(os.path.join(OUT, TAG + '.status.json'), 'w').write(json.dumps(status))

try:
    main()
except Exception:
    open(os.path.join(OUT, TAG + '.error.txt'), 'w').write(traceback.format_exc())
