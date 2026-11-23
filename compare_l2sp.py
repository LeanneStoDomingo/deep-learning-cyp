import glob, json, statistics as st
groups = {}
for d in glob.glob('runs/regression/atom_jepa/*'):
    try:
        c = json.load(open(d + '/config.json'))
        h = [json.loads(l)['macro_ST-RAE'] for l in open(d + '/history.jsonl')]
    except (OSError, ValueError):
        continue
    t, m = c['train'], c['model']
    if len(h) < 8 or m['encoder_lr'] != 1e-5 or m['readout_lr'] != 1e-3 or t['batch_size'] != 8:
        continue
    key = (t.get('schedule', 'constant'), t.get('l2sp', 0))
    h = h[:8]
    groups.setdefault(key, []).append((c['seed'], min(h), h[-1], st.mean(h[2:]), st.pstdev(h[2:])))
for key in sorted(groups):
    rs = sorted(groups[key])
    print('schedule=%s l2sp=%g  (%d seeds: %s)' % (key[0], key[1], len(rs), ','.join(str(r[0]) for r in rs)))
    for seed, best, last, mean, sd in rs:
        print('   seed %-3s best=%.4f last=%.4f mean3-8=%.4f sd=%.3f' % (seed, best, last, mean, sd))
    print('   MEAN best=%.4f last=%.4f mean3-8=%.4f sd=%.3f' % tuple(st.mean(x[i] for x in rs) for i in (1, 2, 3, 4)))
