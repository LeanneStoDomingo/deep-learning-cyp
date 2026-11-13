import glob, json, statistics as st
groups = {}
for d in glob.glob('runs/regression/atom_jepa/*'):
    try:
        c = json.load(open(d + '/config.json'))
        h = [json.loads(l)['macro_ST-RAE'] for l in open(d + '/history.jsonl')]
    except (OSError, ValueError):
        continue
    t, m = c['train'], c['model']
    if len(h) < 8 or t['batch_size'] != 8 or t.get('l2sp', 0) != 0:
        continue
    key = (t.get('schedule', 'constant'), m['encoder_lr'], m['readout_lr'])
    h = h[:8]
    groups.setdefault(key, []).append((c['seed'], min(h), h[-1], st.mean(h[2:]), st.pstdev(h[2:])))
for key in sorted(groups):
    rs = sorted(groups[key])
    print('schedule=%s enc_lr=%g read_lr=%g (%d seeds)' % (key[0], key[1], key[2], len(rs)))
    for seed, best, last, mean, sd in rs:
        print('   seed %-3s best=%.4f last=%.4f mean3-8=%.4f sd=%.3f' % (seed, best, last, mean, sd))
    print('   MEAN best=%.4f last=%.4f mean3-8=%.4f sd=%.3f' % tuple(st.mean(x[i] for x in rs) for i in (1, 2, 3, 4)))
