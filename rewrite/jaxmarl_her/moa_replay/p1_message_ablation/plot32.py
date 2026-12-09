from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p
out=Path(__file__).resolve().parent/'confirm32'
def read(name):
    with (out/name).open() as f: return list(csv.DictReader(f))
a,b=np.array([float(x['success']) for x in read('seeds.csv')]).reshape(-1,2).T*100
c=[r for r in read('curves.csv') if r['metric']=='success']
p.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bfc8d0'})
fig,(l,r)=p.subplots(1,2,figsize=(7.6,3.1),layout='constrained')
blue,red='#007989','#b45223'
for ax in [l,r]:
    ax.grid(axis='y',color='#e4e9ed')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=4)
for col,color,style in [('original',red,'--'),('canonical',blue,'-')]:
    l.plot(np.arange(1,21)/2,[float(x[col])*100 for x in c],style,color=color,lw=2,label=col.title())
l.set(xlim=(0,10),ylim=(0,100),xlabel='Environment steps (millions)',ylabel='Success (%)')
l.legend(frameon=False,loc='upper left')
l.set_title('A   Mean success during training',loc='left',weight='bold',fontsize=10)
d=np.sort(b-a)
r.bar(np.arange(1,33),d,color=np.where(d>0,blue,red),width=.8)
r.axhline(0,color='#455568',lw=.8)
r.axhline(d.mean(),ls='--',color='#455568',lw=1)
r.text(1,d.mean()+3,'Mean +22.2 pp',fontsize=9)
r.set(xlim=(0,33),ylim=(-20,70),xticks=[1,8,16,24,32],xlabel='Paired seeds ordered by difference',ylabel='Canonical − Original (pp)')
r.set_title('B   Final success by seed',loc='left',weight='bold',fontsize=10)
for ext in ['png','pdf']: fig.savefig(out/('p1_32.'+ext),dpi=200)
