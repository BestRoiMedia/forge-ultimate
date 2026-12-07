"""Turn BVH motion capture into the skeleton-independent pose set used for training.
Each frame becomes 20 joint positions in the character's own frame: +X to its left, +Y up,
facing -Z, origin on the floor under the pelvis, measured in leg lengths.
Usage: build_dataset_bvh.py ROOT   (reads ROOT/bvh/<set>/**/*.bvh, writes ROOT/dataset.npz/.json)"""
import json, os, sys, numpy as np
ROOT = sys.argv[1]
RATE = 15.0
# Poses kept per second. Long single-activity sets are thinned so they do not swamp the rest.
SET_RATE = {'style100': 6.0}
CANON = ['pelvis', 'chest', 'neck', 'head',
         'clavicle_l', 'upperarm_l', 'lowerarm_l', 'hand_l', 'clavicle_r', 'upperarm_r', 'lowerarm_r', 'hand_r',
         'thigh_l', 'calf_l', 'foot_l', 'ball_l', 'thigh_r', 'calf_r', 'foot_r', 'ball_r']
J = {n: i for i, n in enumerate(CANON)}
# canonical joint -> candidate BVH joint names, first match wins ({S} = Left/Right)
NAMES = {'pelvis': ['Hips'], 'chest': ['Spine1', 'Chest4', 'Chest3', 'Chest2', 'Chest', 'Spine'], 'neck': ['Neck1', 'Neck'], 'head': ['Head'],
         'clavicle': ['{S}Shoulder', '{S}Collar'], 'upperarm': ['{S}Arm', '{S}Shoulder'], 'lowerarm': ['{S}ForeArm', '{S}Elbow'],
         'hand': ['{S}Hand', '{S}Wrist'], 'thigh': ['{S}UpLeg', '{S}Hip'], 'calf': ['{S}Leg', '{S}Knee'],
         'foot': ['{S}Foot', '{S}Ankle'], 'ball': ['{S}ToeBase', '{S}Toe']}

def read_bvh(path):
    names, parents, offsets, channels = [], [], [], []
    stack = []; frames = None; dt = None
    with open(path) as f:
        it = iter(f)
        for line in it:
            t = line.split()
            if not t: continue
            if t[0] in ('ROOT', 'JOINT'):
                names.append(t[1]); parents.append(stack[-1] if stack else -1); offsets.append([0, 0, 0]); channels.append([]); pending = len(names) - 1
            elif t[0] == 'End':
                pending = None
            elif t[0] == '{':
                stack.append(pending if pending is not None else -2)
            elif t[0] == '}':
                stack.pop()
            elif t[0] == 'OFFSET' and stack and stack[-1] >= 0 and pending is not None and stack[-1] == pending:
                offsets[pending] = [float(x) for x in t[1:4]]
            elif t[0] == 'CHANNELS':
                channels[stack[-1]] = t[2:]
            elif t[0] == 'Frames:':
                frames = int(t[1])
            elif t[0] == 'Frame' and t[1] == 'Time:':
                dt = float(t[2]); break
        data = np.loadtxt(it, dtype=np.float64, ndmin=2)
    return names, parents, np.array(offsets), channels, data[:frames], dt

def axis_rot(axis, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); z, o = np.zeros_like(a), np.ones_like(a)
    if axis == 'X': m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == 'Y': m = [[c, z, s], [z, o, z], [-s, z, c]]
    else: m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.stack([np.stack(r, -1) for r in m], -2)

def world_positions(names, parents, offsets, channels, data):
    nf = len(data); col = 0
    R = [None] * len(names); P = [None] * len(names)
    for j in range(len(names)):
        local = np.broadcast_to(np.eye(3), (nf, 3, 3)).copy(); t = np.broadcast_to(offsets[j], (nf, 3)).copy()
        for ch in channels[j]:
            v = data[:, col]; col += 1
            if ch.endswith('position'): t[:, 'XYZ'.index(ch[0])] = v
            else: local = local @ axis_rot(ch[0], v)
        if parents[j] < 0: R[j], P[j] = local, t
        else:
            R[j] = R[parents[j]] @ local; P[j] = P[parents[j]] + np.einsum('nij,nj->ni', R[parents[j]], t)
    return P

def pick(names, key, side=None):
    for cand in NAMES[key]:
        n = cand.replace('{S}', side) if side else cand
        if n in names: return names.index(n)
    return None

frames_out, clip_ids, roots, clips = [], [], [], []
stats = {}
bvh_root = os.path.join(ROOT, 'bvh')
for tag in sorted(os.listdir(bvh_root)):
    st = stats.setdefault(tag, {'files': 0, 'kept': 0, 'frames': 0, 'bad': 0, 'unmapped': 0})
    for folder, _, files in os.walk(os.path.join(bvh_root, tag)):
        for fn in sorted(files):
            if not fn.lower().endswith('.bvh'): continue
            st['files'] += 1
            try:
                names, parents, offsets, channels, data, dt = read_bvh(os.path.join(folder, fn))
                step = max(1, int(round((1.0 / dt) / SET_RATE.get(tag, RATE))))
                data = data[::step]
                if len(data) < 2: st['bad'] += 1; continue
                P = world_positions(names, parents, offsets, channels, data)
            except Exception:
                st['bad'] += 1; continue
            idx = {'pelvis': pick(names, 'pelvis'), 'chest': pick(names, 'chest'), 'neck': pick(names, 'neck'), 'head': pick(names, 'head')}
            for s, side in (('l', 'Left'), ('r', 'Right')):
                for key in ('clavicle', 'upperarm', 'lowerarm', 'hand', 'thigh', 'calf', 'foot', 'ball'):
                    idx[key + '_' + s] = pick(names, key, side)
                # in the Collar/Shoulder/Elbow naming, "Shoulder" is the upper arm
                if (side + 'Collar') in names: idx['clavicle_' + s] = names.index(side + 'Collar'); idx['upperarm_' + s] = names.index(side + 'Shoulder')
            need = [k for k in CANON if not k.startswith(('clavicle', 'ball', 'neck'))]
            if any(idx.get(k) is None for k in need): st['unmapped'] += 1; continue
            g = lambda k: P[idx[k]]
            nf = len(data)
            leg = float(np.linalg.norm(g('thigh_l')[0] - g('calf_l')[0]) + np.linalg.norm(g('calf_l')[0] - g('foot_l')[0]))
            if not leg > 1e-6: st['bad'] += 1; continue
            up = np.array([0, 1.0, 0])
            left = g('thigh_l') - g('thigh_r'); left[:, 1] = 0
            ln = np.linalg.norm(left, axis=-1, keepdims=True)
            if (ln < 1e-6 * leg).any(): st['bad'] += 1; continue
            left /= ln
            fwd = np.cross(left, np.broadcast_to(up, left.shape))
            toes = []
            for s in 'lr':
                if idx.get('ball_' + s) is not None:
                    d = g('ball_' + s) - g('foot_' + s); d[:, 1] = 0; toes.append((d * fwd).sum(-1))
            if toes and np.mean(toes) < 0: fwd = -fwd
            # The capture floor: the lowest the feet reach in this clip.
            lows = [g(k)[:, 1] for k in ('foot_l', 'foot_r', 'ball_l', 'ball_r') if idx.get(k) is not None]
            floor = float(np.percentile(np.min(lows, axis=0), 2))
            origin = g('pelvis').copy(); origin[:, 1] = floor
            out = np.zeros((nf, len(CANON), 3), np.float32)
            def put(name, p):
                d = p - origin
                out[:, J[name], 0] = (d * left).sum(-1) / leg
                out[:, J[name], 1] = d[:, 1] / leg
                out[:, J[name], 2] = -(d * fwd).sum(-1) / leg
            for name in CANON:
                if idx.get(name) is not None: put(name, g(name))
            if idx.get('neck') is None: put('neck', g('chest') + 0.6 * (g('head') - g('chest')))
            for s in 'lr':
                if idx.get('clavicle_' + s) is None: put('clavicle_' + s, 0.5 * (g('chest') + g('upperarm_' + s)))
                if idx.get('ball_' + s) is None:
                    p = g('foot_' + s) + fwd * 0.17 * leg; p[:, 1] = floor + 0.03 * leg; put('ball_' + s, p)
            # Marker ankles sit above the sole; shift so standing feet match a rig's ankle height.
            if not np.isfinite(out).all() or np.abs(out).max() > 8: st['bad'] += 1; continue
            heading = np.arctan2(fwd[:, 0], fwd[:, 2])
            clips.append({'tag': tag, 'path': os.path.relpath(os.path.join(folder, fn), bvh_root).replace('\\', '/'), 'fps': (1.0 / dt) / step,
                          'start': int(sum(len(f) for f in frames_out)), 'frames': nf, 'leg': leg})
            frames_out.append(out); clip_ids.append(np.full(nf, len(clips) - 1, np.int32))
            roots.append(np.stack([origin[:, 0] / leg, origin[:, 2] / leg, heading], -1).astype(np.float32))
            st['kept'] += 1; st['frames'] += nf
poses = np.concatenate(frames_out); ids = np.concatenate(clip_ids); root = np.concatenate(roots)
np.savez(os.path.join(ROOT, 'dataset.npz'), poses=poses, clip=ids, root=root)
for c in clips: c['leg_cm'] = 85.0  # report errors for an adult of average build
json.dump({'joints': CANON, 'clips': clips, 'stats': stats}, open(os.path.join(ROOT, 'dataset.json'), 'w'))
print(json.dumps({'frames': int(len(poses)), 'clips': len(clips), 'stats': stats,
                  'mean_pose_y': {n: round(float(poses[:, i, 1].mean()), 3) for i, n in enumerate(CANON)},
                  'mean_hand_l_x': float(poses[:, J['hand_l'], 0].mean()),
                  'toe_ahead_of_ankle': float(poses[:, J['foot_l'], 2].mean() - poses[:, J['ball_l'], 2].mean())}, indent=1))
