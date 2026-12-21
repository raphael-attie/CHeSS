import json, csv, glob, os, statistics as st
def scores(p): return json.load(open(p))
def metrics(p):
    return {r['date']: r for r in csv.DictReader(open(p))}
def pooled(rows):
    i=sum(float(r['intersection_px']) for r in rows); t=sum(float(r['target_px']) for r in rows); p=sum(float(r['predicted_px']) for r in rows)
    return dict(n=len(rows), iou=st.mean(float(r['iou']) for r in rows), bf1=st.mean(float(r['boundary_f1']) for r in rows),
                dice=st.mean(float(r['dice_coef']) for r in rows), prec=i/p if p else float('nan'), rec=i/t, piou=i/(t+p-i))
def show(label, per):
    keys=['iou','piou','dice','bf1','prec','rec']
    print(f"{label:42s} n={per[0]['n']:3d} runs={len(per)} "+" ".join(f"{k}={st.mean(x[k] for x in per):.3f}" for k in keys)+"  iou per run: "+", ".join(f"{x['iou']:.3f}" for x in per))
# Surya
sur={}
for crit in ['best-val_iou','best-val_loss']:
    print('==', crit)
    for tgt,pat in [('union','stride_c0.8_union'),('pruned','stride_c0.8_spoca_pruned'),('acwe','acwe_acwe')]:
        for tag,runs in [('first',[f'{pat}_s42']),('tuned',[f'{pat}_t2_s0',f'{pat}_t2_s1'])]:
            per=[]
            for r in runs:
                m=metrics(f'wsl/{r}/test_{crit}/scored/metrics.csv'); per.append(pooled(list(m.values())))
                sur[(crit,tgt,tag,r)]=m
            show(f'Surya {tgt} {tag}', per)
dates={t:set(next(v for k,v in sur.items() if k[0]=='best-val_iou' and k[1]==t)) for t in ['union','pruned','acwe']}
print({t:len(d) for t,d in dates.items()})
print('== baselines, all test images and restricted to the Surya test dates')
for tgt,name,test in [('union','union','test_union_c0.8'),('pruned','spoca_pruned','test_spoca_pruned_c0.8'),('acwe','acwe112','test_acwe')]:
    for arch,root in [('unet','spark/comparison_all'),('resunet','spark/comparison_all'),('resunet','spark/resunet_fixed')]:
        full=[];sub=[]
        for s in range(3):
            g=glob.glob(f'{root}/{name}_std_{arch}_s{s}/test_*/metrics.csv')
            if not g: continue
            m=metrics(g[0]); full.append(pooled(list(m.values())))
            miss=dates[tgt]-set(m); extra=set(m)-dates[tgt]
            sub.append(pooled([m[d] for d in sorted(dates[tgt]&set(m))]))
            if s==0: print('   ',os.path.dirname(g[0]), 'missing in baseline:',len(miss),'not in Surya set:',len(extra), sorted(extra)[:3] if len(extra)<5 else '')
        if full:
            show(f'{tgt} {arch} {root.split("/")[1]} full', full); show(f'{tgt} {arch} {root.split("/")[1]} same dates', sub)
