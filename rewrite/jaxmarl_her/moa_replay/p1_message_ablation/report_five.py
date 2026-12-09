"""Five-arm paired contrasts. Rates are fractions. Pointwise 95% percentile intervals."""
import csv, json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
out = here/'extra32'
metrics = 'success shuffled use avg_success avg_use cf_follow swap_follow GM KM ZM'.split()
arms = dict(base=(0,'replay',False),zero=(0,'replay',True),logged=(1,'logged',False),
            original_goal=(1,'original_goal',False),replay=(1,'replay',False))
data = {}
reference = None
for arm, config in arms.items():
    blocks = []
    for root in range(6120701,6120705):
        folder = here/'confirm32' if arm in ('logged','replay') else out
        obj = json.loads((folder/f'{root}_{arm}.json').read_text())
        a = obj['args'].copy()
        a.pop('out')
        assert a.pop('seed')==root
        assert (a.pop('moa'),a.pop('moa_message'),a.pop('keep_moa_head',False))==config
        d = obj['methods']['canon']
        common = (a,d['final_cols'],d['cols'],d['mi_cols'])
        if reference is None: reference=common
        assert common==reference and a['timesteps']==1e7 and a['k']==8 and a['listener']=='attn'
        f,c,i = [np.asarray(d[key]) for key in ('final','curve','mi')]
        assert (f.shape,c.shape,i.shape)==((8,9),(8,20,5),(8,20,3))
        assert all(np.isfinite(x).all() for x in (f,c,i))
        blocks.append(np.column_stack([f[:,1],f[:,3],f[:,1]-f[:,3],c[:,:,1].mean(1),
                       (c[:,:,1]-c[:,:,3]).mean(1),f[:,5],f[:,7],i[:,-1]]))
    data[arm]=np.vstack(blocks)
    print(arm,data[arm].mean(0).round(4))
with (out/'five_means.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['arm',*metrics])
    for arm,x in data.items(): w.writerow([arm,*x.mean(0)])
weights=np.random.default_rng(20261207).multinomial(32,np.ones(32)/32,size=10000)/32
with (out/'five_effects.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['left','right','metric','difference','lo','hi','wins','ties','batch1','batch2','batch3','batch4'])
    for k,left in enumerate(arms):
        for right in list(arms)[:k]:
            diff=data[left]-data[right]
            lo,hi=np.percentile(weights@diff,[2.5,97.5],axis=0)
            for j,metric in enumerate(metrics):
                v=diff[:,j]
                row=[left,right,metric,v.mean(),lo[j],hi[j],int((v>0).sum()),int((v==0).sum()),*v.reshape(4,8).mean(1)]
                w.writerow(row)
                if j==0 or (left=='replay' and right=='original_goal'):
                    print(*row[:3],np.round(row[3:],4))
