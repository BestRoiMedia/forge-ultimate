"""Train the pose completion network: a few known joint positions in, the whole pose out."""
import json, os, sys, time, struct, numpy as np, torch, torch.nn as nn
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PC_MOCAP_ROOT', '.')
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
torch.manual_seed(7); np.random.seed(7)
dev = 'cuda'
meta = json.load(open(os.path.join(ROOT, 'dataset.json'))); CANON = meta['joints']; NJ = len(CANON)
d = np.load(os.path.join(ROOT, 'dataset.npz')); poses = d['poses']; clip = d['clip']
J = {n: i for i, n in enumerate(CANON)}
nclips = int(clip.max()) + 1
rng = np.random.default_rng(7); val_clips = rng.random(nclips) < 0.08
is_val = val_clips[clip]
# Optional third argument: train on these sets only (comma separated), still test on all.
TAGS = sys.argv[3].split(',') if len(sys.argv) > 3 else None
OUT = sys.argv[4] if len(sys.argv) > 4 else 'pose_model'
clip_tag = np.array([c['tag'] for c in meta['clips']])
use = np.isin(clip_tag, TAGS)[clip] if TAGS else np.ones(len(clip), bool)
train = torch.tensor(poses[~is_val & use], device=dev); val = torch.tensor(poses[is_val], device=dev)
val_tag = clip_tag[clip[is_val]]
swap = [J[n[:-1] + ('r' if n.endswith('_l') else 'l')] if n[-2:] in ('_l', '_r') else J[n] for n in CANON]
EFFECT = [J[n] for n in ('pelvis', 'head', 'hand_l', 'hand_r', 'foot_l', 'foot_r')]
BONES = [(J[a], J[b]) for a, b in [('pelvis', 'chest'), ('chest', 'neck'), ('neck', 'head')] +
         [(x + s, y + s) for s in ('_l', '_r') for x, y in [('clavicle', 'upperarm'), ('upperarm', 'lowerarm'), ('lowerarm', 'hand'), ('thigh', 'calf'), ('calf', 'foot'), ('foot', 'ball')]]]
mean = train.mean(0, keepdim=True); std = train.std(0, keepdim=True).clamp_min(0.05)

def augment(x):
    n = x.shape[0]
    flip = torch.rand(n, device=dev) < 0.5
    x = torch.where(flip[:, None, None], x[:, swap] * torch.tensor([-1.0, 1, 1], device=dev), x)
    a = torch.randn(n, device=dev) * 0.2  # the frame the targets arrive in is only roughly the body's
    c, s = torch.cos(a)[:, None], torch.sin(a)[:, None]
    X, Z = x[..., 0] * c + x[..., 2] * s, -x[..., 0] * s + x[..., 2] * c
    shift = torch.randn(n, 1, 2, device=dev) * 0.1
    return torch.stack([X + shift[..., 0], x[..., 1], Z + shift[..., 1]], -1)
def masks(n, effect_p=0.5):
    m = torch.zeros(n, NJ, device=dev)
    m[:, EFFECT] = (torch.rand(n, len(EFFECT), device=dev) < effect_p).float()
    m = torch.maximum(m, (torch.rand(n, NJ, device=dev) < 0.04).float())
    empty = m.sum(1) == 0
    m[empty, J['foot_l']] = 1; m[empty, J['foot_r']] = 1
    return m
class Net(nn.Module):
    def __init__(s, width=768):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(NJ * 4, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                              nn.Linear(width, width), nn.ReLU(), nn.Linear(width, NJ * 3))
    def forward(s, x, m):
        z = (x - mean) / std * m[..., None]
        return s.net(torch.cat([z.flatten(1), m], 1)).view(-1, NJ, 3) * std + mean
net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-5)
B = 4096; steps = EPOCHS * (len(train) // B + 1); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
def loss_fn(pred, x, m):
    err = ((pred - x) ** 2).sum(-1)
    lp = torch.stack([(pred[:, a] - pred[:, b]).norm(dim=-1) for a, b in BONES], 1)
    lt = torch.stack([(x[:, a] - x[:, b]).norm(dim=-1) for a, b in BONES], 1)
    return err.mean() + 3 * (err * m).sum() / m.sum().clamp_min(1) + ((lp - lt) ** 2).mean()
t0 = time.time(); log = []
for ep in range(EPOCHS):
    perm = torch.randperm(len(train), device=dev); tot = 0; nb = 0
    for i in range(0, len(train), B):
        x = augment(train[perm[i:i + B]]); m = masks(len(x))
        loss = loss_fn(net(x, m), x, m)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item(); nb += 1
    log.append(tot / nb)
    if ep % 5 == 0 or ep == EPOCHS - 1: print('epoch', ep, 'loss', round(tot / nb, 5), 'sec', round(time.time() - t0), flush=True)
leg_cm = float(np.mean([c['leg_cm'] for c in meta['clips']]))
def evaluate(names, baseline=False):
    m = torch.zeros(len(val), NJ, device=dev); m[:, [J[n] for n in names]] = 1
    with torch.no_grad():
        pred = mean.expand(len(val), -1, -1) if baseline else torch.cat([net(val[i:i + 65536], m[i:i + 65536]) for i in range(0, len(val), 65536)])
    e = (pred - val).norm(dim=-1) * leg_cm
    out = {'all_cm': round(e.mean().item(), 2), 'unknown_cm': round((e * (1 - m)).sum().item() / (1 - m).sum().item(), 2),
           'known_cm': round((e * m).sum().item() / max(1, m.sum().item()), 2)}
    for tag in sorted(set(val_tag)):  # error on the joints it had to supply, per source
        pick = torch.tensor(val_tag == tag, device=dev)
        out['unknown_cm_' + tag] = round((e[pick] * (1 - m[pick])).sum().item() / (1 - m[pick]).sum().item(), 2)
    return out
report = {'trained_on': TAGS or sorted(set(clip_tag)), 'frames_train': len(train), 'frames_val': len(val), 'clips': nclips, 'epochs': EPOCHS, 'seconds': round(time.time() - t0),
          'leg_cm': leg_cm, 'final_loss': log[-1],
          'val': {'mean_pose_baseline': evaluate(['foot_l'], True),
                  'feet': evaluate(['foot_l', 'foot_r']),
                  'feet_hands': evaluate(['foot_l', 'foot_r', 'hand_l', 'hand_r']),
                  'feet_hands_head': evaluate(['foot_l', 'foot_r', 'hand_l', 'hand_r', 'head']),
                  'feet_pelvis': evaluate(['foot_l', 'foot_r', 'pelvis']),
                  'hands': evaluate(['hand_l', 'hand_r']),
                  'all_effectors': evaluate(['pelvis', 'head', 'foot_l', 'foot_r', 'hand_l', 'hand_r'])}}
layers = [l for l in net.net if isinstance(l, nn.Linear)]
header = {'format': 'forge.pose_model/1', 'joints': CANON, 'layers': [[l.in_features, l.out_features] for l in layers],
          'activation': 'relu', 'unit': 'leg_lengths', 'frame': '+X left, +Y up, faces -Z, origin on the floor under the pelvis',
          'input': 'for each joint: (position - mean) / std * known, then the 20 known flags',
          'mean': mean.flatten().tolist(), 'std': std.flatten().tolist(), 'report': report}
blob = json.dumps(header).encode()
with open(os.path.join(ROOT, OUT + '.fpm'), 'wb') as f:
    f.write(b'FPOSE001'); f.write(struct.pack('<I', len(blob))); f.write(blob)
    for l in layers:
        f.write(l.weight.detach().cpu().numpy().astype('<f4').tobytes()); f.write(l.bias.detach().cpu().numpy().astype('<f4').tobytes())
# Reference outputs for checking another implementation of the forward pass.
m = torch.zeros(4, NJ, device=dev); m[:, [J['foot_l'], J['foot_r'], J['hand_l']]] = 1
with torch.no_grad(): ref = net(val[:4], m)
json.dump({'input': val[:4].tolist(), 'mask': m.tolist(), 'output': ref.tolist()}, open(os.path.join(ROOT, OUT + '.check.json'), 'w'))
json.dump(report, open(os.path.join(ROOT, OUT + '.report.json'), 'w'), indent=1)
print(json.dumps(report, indent=1))
