"""Revalidate the 20 source files, regenerate the two CSVs and plot the five arms."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_five import data, here, out, weights

labels = ['No MOA','Zero weight','Logged word','Original goal','Replay goal']
colors = ['#465568','#8998ad','#386cb0','#bd6032','#008277']
fig = plt.figure(figsize=(12,6.4),facecolor='white')
plt.rcParams.update({'font.size':10,'text.color':'#1c3448','axes.labelcolor':'#1c3448',
                     'xtick.color':'#42576b','ytick.color':'#42576b','pdf.fonttype':42})
a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(left=.065,right=.96,top=.76,bottom=.28,wspace=.45)
fig.text(.064,.91,'Which message should condition action prediction?',size=19,weight='bold')
fig.text(.065,.852,'Eight goals   /   Learned speaker   /   CHR in all five conditions   /   32 matched training keys per condition',size=11)
for ax,title in zip([a,b],['A    Success during training','B    Final success by auxiliary input']):
    ax.set_title(title,loc='left',pad=16,weight='bold')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
a.grid(axis='y',color='#dee6ec')
b.grid(axis='x',color='#dee6ec')
ticks=np.arange(0,101,25)
a.set(xticks=np.arange(0,11,2),xlim=(0,10.1),ylim=(0,100),yticks=ticks,yticklabels=[f'{n}%' for n in ticks],xlabel='Environment steps (millions)')
b.set(xlim=(0,107),xticks=ticks,xticklabels=[f'{n}%' for n in ticks],yticks=range(5),yticklabels=labels,ylim=(4.55,-.55))
for j,(arm,x) in enumerate(data.items()):
    folder=here/'confirm32' if arm in ('logged','replay') else out
    curves=np.vstack([np.array(json.loads((folder/f'{r}_{arm}.json').read_text())['methods']['canon']['curve'])[:,:,1] for r in range(6120701,6120705)])
    a.plot(np.arange(1,21)/2,100*curves.mean(0),color=colors[j],lw=3 if j==4 else 2,ls=['-','--','-.',':','-'][j],label=labels[j])
    v=x[:,0]*100
    lo,hi=np.percentile(weights@v,[2.5,97.5])
    b.plot([lo,hi],[j,j],color=colors[j],lw=3,solid_capstyle='round')
    b.scatter(v.mean(),j,color=colors[j],s=82,edgecolor='white',zorder=4)
    b.scatter(x[:,1].mean()*100,j,marker='x',color='#687783',s=45)
    b.text(hi+2,j,f'{v.mean():.1f}%',va='center',weight='bold',color=colors[j])
b.set_xlabel('●  Normal messages       ×  Shuffled messages',labelpad=9)
fig.legend(loc='lower center',bbox_to_anchor=(.5,.112),ncol=5,frameon=False)
fig.text(.065,.057,'Dots show means with pointwise 95% bootstrap intervals across keys. Final evaluation uses separate draws from the training curve.',size=9)
for ext in ('png','pdf'):
    fig.savefig(here/f'moa_message_ablation.{ext}',dpi=190)
