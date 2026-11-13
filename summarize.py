import glob, json, statistics as st
rows = []
dirs = glob.glob('runs/regression/atom_jepa/*') + glob.glob('runs/optuna/*/trial_*')
for d in dirs:
    try:
        c = json.load(open(d + '/config.json'))
        h = [json.loads(l) for l in open(d + '/history.jsonl')]
    except (OSError, ValueError):
        continue
    v = [r['macro_ST-RAE'] for r in h]
    if len(v) < 3:
        continue
    late = v[2:]
    m, t = c['model'], c['train']
    best = min(v)
    name = '/'.join(d.split('/')[-2:])
    rows.append((best, '%-30s seed=%-3s ep=%-2s elr=%.1e rlr=%.1e bs=%-2s l2sp=%.1e | best=%.4f@%-2d | mean(3..end)=%.4f sd=%.3f' % (
        name, c['seed'], t['epochs'], m['encoder_lr'], m['readout_lr'], t['batch_size'], t.get('l2sp', 0),
        best, v.index(best) + 1, st.mean(late), st.pstdev(late))))
for _, line in sorted(rows):
    print(line)
