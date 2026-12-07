"""Turn the Unreal pose dumps into one skeleton-independent pose set.
Each frame becomes 20 joint positions in the character's own frame: +X to its left, +Y up,
facing -Z, origin on the floor under the pelvis, measured in leg lengths."""
import json, os, sys, numpy as np
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PC_MOCAP_ROOT', '.')
POSES = os.path.join(ROOT, 'poses')
CANON = ['pelvis', 'chest', 'neck', 'head',
         'clavicle_l', 'upperarm_l', 'lowerarm_l', 'hand_l', 'clavicle_r', 'upperarm_r', 'lowerarm_r', 'hand_r',
         'thigh_l', 'calf_l', 'foot_l', 'ball_l', 'thigh_r', 'calf_r', 'foot_r', 'ball_r']
J = {n: i for i, n in enumerate(CANON)}

def qrot(q, v):
    u = q[..., :3]; w = q[..., 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)
def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw*bx + ax*bw + ay*bz - az*by, aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw, aw*bw - ax*bx - ay*by - az*bz], -1)

frames_out, clip_ids, roots, clips = [], [], [], []
seen = set(); stats = {}
for tag_file in sorted(f for f in os.listdir(POSES) if f.endswith('.jsonl')):
    tag = tag_file[:-6]
    data = np.memmap(os.path.join(POSES, tag + '.bin'), dtype=np.float32, mode='r')
    st = stats.setdefault(tag, {'clips': 0, 'kept': 0, 'frames': 0, 'duplicate': 0, 'additive': 0, 'not_humanoid': 0, 'bad': 0})
    for line in open(os.path.join(POSES, tag_file)):
        rec = json.loads(line); st['clips'] += 1
        if rec.get('status') != 'ok':
            st['not_humanoid'] += 1; continue
        if 'NONE' not in rec.get('additive', 'NONE').upper():
            st['additive'] += 1; continue
        nb, nf = len(rec['bones']), rec['frames']
        raw = np.array(data[rec['offset'] // 4: rec['offset'] // 4 + nf * nb * 7]).reshape(nf, nb, 7)
        if raw.shape[0] != nf or not np.isfinite(raw).all():
            st['bad'] += 1; continue
        pos = np.zeros((nf, nb, 3), np.float64); rot = np.zeros((nf, nb, 4), np.float64)
        for b, parent in enumerate(rec['parents']):
            q = raw[:, b, 3:7].astype(np.float64); q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12
            if parent < 0:
                pos[:, b] = raw[:, b, :3]; rot[:, b] = q
            else:
                pos[:, b] = pos[:, parent] + qrot(rot[:, parent], raw[:, b, :3].astype(np.float64))
                rot[:, b] = qmul(rot[:, parent], q)
        idx = {k: rec['bones'].index(v) for k, v in rec['joints'].items()}
        g = lambda k: pos[:, idx[k]]
        leg = float(np.linalg.norm(g('thigh_l')[0] - g('calf_l')[0]) + np.linalg.norm(g('calf_l')[0] - g('foot_l')[0]))
        if not (20 < leg < 200):
            st['bad'] += 1; continue
        up = np.array([0, 0, 1.0])
        left = g('thigh_l') - g('thigh_r'); left[:, 2] = 0
        ln = np.linalg.norm(left, axis=-1, keepdims=True)
        if (ln < 1e-3).any():
            st['bad'] += 1; continue
        left /= ln
        fwd = np.cross(np.broadcast_to(up, left.shape), left)
        toes = []
        for s in 'lr':
            if 'ball_' + s in idx:
                d = g('ball_' + s) - g('foot_' + s); d[:, 2] = 0; toes.append((d * fwd).sum(-1))
        if toes and np.mean(toes) < 0:
            fwd = -fwd
        origin = g('pelvis').copy(); origin[:, 2] = 0
        out = np.zeros((nf, len(CANON), 3), np.float32)
        def put(name, p):
            d = p - origin
            out[:, J[name], 0] = (d * left).sum(-1) / leg
            out[:, J[name], 1] = d[:, 2] / leg
            out[:, J[name], 2] = -(d * fwd).sum(-1) / leg
        for name in CANON:
            if name in idx:
                put(name, g(name))
        if 'neck' not in idx:
            put('neck', g('chest') + 0.6 * (g('head') - g('chest')))
        for s in 'lr':
            if 'clavicle_' + s not in idx:
                put('clavicle_' + s, 0.5 * (g('chest') + g('upperarm_' + s)))
            if 'ball_' + s not in idx:
                p = g('foot_' + s) + fwd * 0.17 * leg; p[:, 2] = np.minimum(g('foot_' + s)[:, 2], 0.03 * leg)
                put('ball_' + s, p)
        if np.abs(out).max() > 8:
            st['bad'] += 1; continue
        key = (rec['path'].split('/')[-1], nf, round(float(out[0].sum()), 2), round(float(out[-1].sum()), 2))
        if key in seen:
            st['duplicate'] += 1; continue
        seen.add(key)
        heading = np.arctan2(fwd[:, 0], fwd[:, 1])
        clips.append({'tag': tag, 'path': rec['path'], 'fps': rec['fps'], 'start': int(sum(len(f) for f in frames_out)),
                      'frames': nf, 'leg_cm': leg, 'skeleton': rec.get('skeleton', '')})
        frames_out.append(out); clip_ids.append(np.full(nf, len(clips) - 1, np.int32))
        roots.append(np.stack([origin[:, 0] / leg, origin[:, 1] / leg, heading], -1).astype(np.float32))
        st['kept'] += 1; st['frames'] += nf
poses = np.concatenate(frames_out); ids = np.concatenate(clip_ids); root = np.concatenate(roots)
np.savez(os.path.join(ROOT, 'dataset.npz'), poses=poses, clip=ids, root=root)
json.dump({'joints': CANON, 'clips': clips, 'stats': stats}, open(os.path.join(ROOT, 'dataset.json'), 'w'))
print(json.dumps({'frames': int(len(poses)), 'clips': len(clips), 'stats': stats,
                  'mean_pose_y': [round(float(v), 3) for v in poses[:, :, 1].mean(0)],
                  'mean_hand_l_x': float(poses[:, J['hand_l'], 0].mean()), 'mean_ball_z': float(poses[:, J['ball_l'], 2].mean() - poses[:, J['foot_l'], 2].mean())}, indent=1))
