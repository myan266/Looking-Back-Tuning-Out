"""P1 confirmation. Keep the exploratory 8 pairs out of these estimates."""
from pathlib import Path
import csv,json
import numpy as np

OUT=Path(__file__).resolve().parent/'confirm32'
ROOTS=list(range(6120701,6120705))
NAMES=['success','shuffled','use','avg_success','avg_use','cf_follow','swap_follow','distinct','GM','KM','ZM']
def write(folder,name,header,rows):
    with (folder/name).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def report(folder=OUT):
    ref=None
    data=[]
    for root in ROOTS:
        pair=[]
        for mode in ['logged','replay']:
            obj=json.loads((folder/f'{root}_{mode}.json').read_text())
            a=obj['args'].copy()
            assert a.pop('seed')==root and a.pop('moa_message')==mode
            a.pop('out')
            if ref is None: ref=a
            assert a==ref
            for key,v in dict(k=8,listener='attn',seeds=8,methods='canon',moa=1,si=0,pl=0,
                              fixed_speaker=-1,timesteps=10000000,ratio=.8,reward='sparse').items():
                assert a[key]==v
            d=obj['methods']['canon']
            assert d['final_cols']==['return','success','return_shuffled','success_shuffled','distinct_msgs','cf_follow','cf_stay','swap_follow','swap_stay']
            assert d['cols']==d['final_cols'][:5] and d['mi_cols']==['I(G;M)','I(K;M)','I(Z;M)']
            f,c,i=[np.asarray(d[x]) for x in ('final','curve','mi')]
            assert (f.shape,c.shape,i.shape)==((8,9),(8,20,5),(8,20,3))
            assert all(np.isfinite(x).all() for x in (f,c,i))
            assert all(((x>=0)&(x<=1)).all() for x in (f[:,[1,3,5,6,7,8]],c[:,:,[1,3]]))
            use=c[:,:,1]-c[:,:,3]
            pair.append(np.column_stack([f[:,1],f[:,3],f[:,1]-f[:,3],c[:,:,1].mean(1),use.mean(1),
                                         f[:,5],f[:,7],f[:,4],i[:,-1],c[:,:,1],use]))
        data.append(pair)
    orig,canon=np.array(data).transpose(1,0,2,3).reshape(2,32,-1)
    delta=canon-orig
    weights=np.random.default_rng(20261207).multinomial(32,np.ones(32)/32,size=10000)/32
    lo,hi=np.percentile(weights@delta,[2.5,97.5],axis=0)
    tab=np.array([orig.mean(0),canon.mean(0),delta.mean(0),lo,hi,(delta>0).sum(0),(delta==0).sum(0)]).T
    hdr=['original','canonical','delta','lo','hi','wins','ties']
    write(folder,'effects.csv',['metric',*hdr],([n,*row] for n,row in zip(NAMES,tab)))
    write(folder,'curves.csv',['metric','million_steps',*hdr],
          ([n,(j+1)/2,*tab[len(NAMES)+20*i+j]] for i,n in enumerate(['success','use']) for j in range(20)))
    write(folder,'seeds.csv',['root','slot','arm',*NAMES],
          ([ROOTS[j//8],j%8,arm,*x[j,:len(NAMES)]] for j in range(32) for arm,x in [('original',orig),('canonical',canon)]))
    for n,row in zip(NAMES,tab):print(n,*np.round(row,5))
    print('Root differences',delta[:,0].reshape(4,8).mean(1))
if __name__=='__main__':
    report()
