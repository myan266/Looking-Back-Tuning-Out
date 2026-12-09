"""Read archived runs only. Run with Python 3, numpy and matplotlib."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / "results"
METHODS = dict(none="None", naive="HER", consistent="TCHR", canon="CHR", smodel="CHR-log")
COLS = ["return","success","return_shuffled","success_shuffled","distinct_msgs"]
FINAL = COLS + ["cf_follow","cf_stay","swap_follow","swap_stay"]
MI = ["I(G;M)","I(K;M)","I(Z;M)"]
METRICS = ["success","shuffled","use","distinct","cf_follow","cf_stay","swap_follow","swap_stay",
           "GM","KM","ZM","mean_success","mean_use"]
TIME = ["success","shuffled","use","distinct","GM","KM","ZM"]
STEPS = np.arange(1,21)/2
rng = np.random.default_rng(20261207)
N = 10000

def write(name, header, rows):
    with (OUT / (name+".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def source(k, m, a, r):
    folder = "moa" if a else {"canon":"canon_rep","smodel":"smodel"}.get(m,"rep" if r else "attn")
    return f"{folder}/attn_K{k}" + ("" if folder=="attn" else f"_s{r}") + ".json"

def read(k):
    data, curves = {}, {}
    files = {}
    for m in METHODS:
        for a in [0,1]:
            runs, windows = [], []
            for r in range(3):
                path = source(k,m,a,r)
                if path not in files:
                    raw = (ROOT/path).read_bytes()
                    files[path] = json.loads(raw)
                    manifest[path] = dict(sha256=hashlib.sha256(raw).hexdigest(),args=files[path]["args"])
                j = files[path]
                cfg = j["args"]
                common = dict(k=k,seed=r,seeds=32,timesteps=1e7,reward="sparse",radius=.1,ratio=.8,
                              ps=.1,layers=4,hidden=64,fixed_speaker=-1,switch_at=-1,listener="attn",batch=32,ne=20)
                assert all(cfg[key]==v for key,v in common.items()),path
                for key,v in dict(moa=a,si=0,gamma=.9,pl=0,sm_decay=.99,sm_conf=.2).items():
                    if key in cfg or (key=="moa" and a):
                        assert cfg[key]==v,(path,key)
                d = j["methods"][m]
                assert (d["cols"],d["final_cols"],d["mi_cols"])==(COLS,FINAL,MI)
                f,c,i = [np.asarray(d[key]) for key in ("final","curve","mi")]
                assert (f.shape,c.shape,i.shape)==((32,9),(32,20,5),(32,20,3))
                assert all(np.isfinite(x).all() for x in (f,c,i))
                assert all(((x>=0)&(x<=1)).all() for x in (f[:,[1,3,5,6,7,8]],c[:,:,[1,3]]))
                use = c[:,:,1]-c[:,:,3]
                windows.append(np.dstack((c[:,:,1],c[:,:,3],use,c[:,:,4],i)))
                runs.append(np.column_stack((f[:,1],f[:,3],f[:,1]-f[:,3],f[:,4:],i[:,-1],
                                             c[:,:,1].mean(1),use.mean(1))))
            data[m,a], curves[m,a] = np.stack(runs),np.stack(windows)
    return data,curves

def weights():
    # Resample 32 training keys within each of three fixed root batches.
    return rng.multinomial(32,np.ones(32)/32,size=(N,3)).reshape(N,96)/96

def stats(x):
    return np.percentile(x,[2.5,97.5],axis=0).T

manifest,summary,contrasts,series,batches,seeds = {},[],[],[],[],[]
for k in (8,3):
    data,curves = read(k)
    boots,means,lines = {},{},{}
    for (m,a),x in data.items():
        for r,block in enumerate(x):
            batches.append([k,m,a,r,*block.mean(0)])
            for idx,v in enumerate(block):
                seeds.append([k,m,a,r,idx,*v])
        w = weights()
        means[m,a] = x.mean((0,1))
        boots[m,a] = w @ x.reshape(96,-1)
        for metric,mu,ci in zip(METRICS,means[m,a],stats(boots[m,a])):
            summary.append([k,m,a,metric,mu,*ci])
        y = curves[m,a].reshape(96,20,-1)
        avg = y.mean(0)
        ci = stats(w @ y.reshape(96,-1)).reshape(20,len(TIME),2)
        lines[m,a] = avg,ci
        for t,step in enumerate(STEPS):
            for j,key in enumerate(TIME):
                series.append([k,m,a,step,key,avg[t,j],*ci[t,j]])
    for m in [*METHODS,"CHR_minus_None"]:
        def effect(d):
            if m=="CHR_minus_None":
                return (d["canon",1]-d["canon",0])-(d["none",1]-d["none",0])
            return d[m,1]-d[m,0]
        delta = effect(data)
        for metric,mu,ci,roots in zip(METRICS,effect(means),stats(effect(boots)),delta.mean(1).T):
            contrasts.append([k,m,metric,mu,*ci,*roots])
    if k==8:
        plot_data = means,lines
assert len(manifest)==24 and len(seeds)==1920
(OUT/"sources.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
base = ["K","method","moa"]
write("seed_metrics",base+["root","slot",*METRICS],seeds)
write("batches",base+["root",*METRICS],batches)
write("summary",base+["metric","mean","lo","hi"],summary)
write("trajectories",base+["million_steps","metric","mean","lo","hi"],series)
write("effects",["K","method","metric","delta","lo","hi","root0","root1","root2"],contrasts)

plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,
                     "axes.edgecolor":"#B5C1CA","text.color":"#172E40",
                     "xtick.color":"#435768","ytick.color":"#435768"})
colors = {"none":"#B9501C","canon":"#006F88"}
fig, axes = plt.subplots(2,2,figsize=(8.1,5.65))
fig.subplots_adjust(left=.105,right=.975,top=.905,bottom=.155,wspace=.27,hspace=.48)
for ax in axes.flat:
    ax.tick_params(length=0,pad=4)
    ax.set_axisbelow(True)
ax = axes[0,0]
ax.set_title("A   MOA effect on final success (pp)",loc="left",fontsize=10,weight="bold",pad=10)
ax.axvline(0,color="#8899A6",lw=.9)
ax.grid(axis="x",color="#E7EBEF")
for k,offset,col,marker in [(8,.15,"#223E55","o"),(3,-.15,"#8963A8","s")]:
    for y,m in enumerate(reversed(METHODS)):
        row = next(r for r in contrasts if r[:3]==[k,m,"success"])
        mid,lo,hi = np.array(row[3:6])*100
        ax.plot([lo,hi],[y+offset]*2,color=col,lw=1.6)
        ax.plot(mid,y+offset,marker,color=col,ms=4,label=f"K = {k}" if y==0 else None)
ax.set(yticks=range(5),yticklabels=list(reversed(METHODS.values())),xlim=(-54,54),
       xticks=[-40,-20,0,20,40],ylim=(-.55,4.55))
ax.legend(frameon=False,loc="upper right",fontsize=8,handlelength=1,borderpad=0)
for ax,j,title,scale,limit in [
    (axes[0,1],2,"B   Message use (pp)",100,85),
    (axes[1,0],4,"C   Goal–message MI (bits)",1,3),
    (axes[1,1],6,"D   Arrival–message MI (bits)",1,2.2)]:
    ax.set_title(title+"  ·  K = 8",loc="left",fontsize=10,weight="bold",pad=10)
    ax.grid(axis="y",color="#E7EBEF")
    for m in colors:
        for a in (0,1):
            mu,ci = plot_data[1][m,a]
            col = colors[m]
            ax.fill_between(STEPS,*(ci[:,j].T*scale),color=col,alpha=.14,lw=0)
            ax.plot(STEPS,mu[:,j]*scale,color=col,lw=1.85,ls="-" if a else "--",
                    label=METHODS[m]+(" + MOA" if a else ""))
    ax.set(xlim=(0,10),xticks=range(0,11,2),ylim=(-.035*limit,limit),xlabel="Environment steps (millions)")
fig.legend(*axes[0,1].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,
           bbox_to_anchor=(.52,.009),handlelength=2.7)
fig.savefig(OUT/"moa_replay.pdf")
fig.savefig(OUT/"moa_replay.png",dpi=240)
