import glob, json, csv, math, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N = 8  # compare the first 8 epochs (identical to an 8-epoch run when there is no schedule)
GROUPS = {
    'Constant LR (1e-5/1e-3)': ('constant', 1e-5, 1e-3),
    'Constant LR, half (5e-6/5e-4)': ('constant', 5e-6, 5e-4),
    'Cosine (1e-5/1e-3)': ('cosine', 1e-5, 1e-3),
}
COLORS = ['tab:blue', 'tab:green', 'tab:red']

runs = {g: {} for g in GROUPS}   # group -> seed -> list of histories (duplicates averaged later)
targets = None
for d in glob.glob('runs/regression/atom_jepa/*'):
    try:
        c = json.load(open(d + '/config.json'))
        h = [json.loads(l) for l in open(d + '/history.jsonl')]
    except (OSError, ValueError):
        continue
    t, m = c['train'], c['model']
    if len(h) < N or t['batch_size'] != 8 or t.get('l2sp', 0) != 0:
        continue
    key = (t.get('schedule', 'constant'), m['encoder_lr'], m['readout_lr'])
    for g, k in GROUPS.items():
        if key[0] == k[0] and math.isclose(key[1], k[1]) and math.isclose(key[2], k[2]):
            runs[g].setdefault(c['seed'], []).append(h[:N])
            targets = c['targets']

def val(rec, tgt):
    return rec['macro_ST-RAE'] if tgt == 'macro' else rec[tgt]['ST-RAE']

def short(tgt):
    return tgt if tgt == 'macro' else tgt.split('_')[0]

names = ['macro'] + targets
curves = {g: {tgt: {seed: [st.mean(val(h[e], tgt) for h in hists) for e in range(N)]
                    for seed, hists in by_seed.items()}
              for tgt in names} for g, by_seed in runs.items()}

# ---- table: mean over epochs 3-8 (per seed, then across seeds) ----
res = {}
for g in GROUPS:
    for tgt in names:
        seeds = curves[g][tgt]
        if not seeds:
            continue
        per_seed = [st.mean(v[2:]) for v in seeds.values()]
        last = [v[-1] for v in seeds.values()]
        res[(g, tgt)] = (st.mean(per_seed), st.stdev(per_seed) if len(per_seed) > 1 else 0.0, st.mean(last))

print('Seeds per group:', {g: sorted(runs[g]) for g in GROUPS})
print('\nValidation ST-RAE, mean over epochs 3-8 (mean +- sd across seeds). Lower is better.')
header = '%-8s' % 'enzyme' + ''.join('%-32s' % g for g in GROUPS) + 'cosine - constant'
print(header)
for tgt in names:
    line = '%-8s' % short(tgt)
    for g in GROUPS:
        r = res.get((g, tgt))
        line += '%-32s' % ('%.3f +- %.3f' % (r[0], r[1]) if r else 'n/a')
    a, b = res.get(('Cosine (1e-5/1e-3)', tgt)), res.get(('Constant LR (1e-5/1e-3)', tgt))
    line += '%+.3f' % (a[0] - b[0]) if a and b else ''
    print(line)

print('\nValidation ST-RAE at the last epoch (epoch 8), mean across seeds.')
for tgt in names:
    line = '%-8s' % short(tgt)
    for g in GROUPS:
        r = res.get((g, tgt))
        line += '%-32s' % ('%.3f' % r[2] if r else 'n/a')
    print(line)

with open('per_enzyme_validation.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['group', 'target', 'mean_ep3_8', 'sd_across_seeds', 'last_epoch'])
    for (g, tgt), (m_, s_, l_) in res.items():
        w.writerow([g, short(tgt), round(m_, 4), round(s_, 4), round(l_, 4)])

# ---- figure: validation curves, macro + each enzyme ----
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
axes = axes.ravel()
for ax, tgt in zip(axes, names):
    for color, g in zip(COLORS, GROUPS):
        seeds = curves[g][tgt]
        for v in seeds.values():
            ax.plot(range(1, N + 1), v, color=color, alpha=0.25, lw=1)
        if seeds:
            mean = [st.mean(v[e] for v in seeds.values()) for e in range(N)]
            ax.plot(range(1, N + 1), mean, color=color, lw=2.5, label=g)
    ax.set_title(short(tgt)); ax.set_xlabel('epoch'); ax.set_ylabel('validation ST-RAE')
    ax.grid(alpha=0.3)
for ax in axes[len(names):]:
    ax.axis('off')
axes[0].legend(fontsize=8)
fig.suptitle('Atom-JEPA regression: validation ST-RAE per epoch (thin = seeds, thick = mean; lower is better)')
fig.tight_layout()
fig.savefig('val_curves.png', dpi=150)
print('\nWrote per_enzyme_validation.csv and val_curves.png')
