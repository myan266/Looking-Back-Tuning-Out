"""Paired analysis of completed P1 runs. Rates stored as fractions."""
import csv
import json
from pathlib import Path
import numpy as np

def read(folder):
    data = {}
    reference = None
    for arm in ("replay","logged","base"):
        obj = json.loads((folder / (arm+".json")).read_text())
        args = obj["args"].copy()
        assert args.pop("moa_message") == ("logged" if arm=="logged" else "replay")
        assert args.pop("moa") == (0 if arm=="base" else 1)
        args.pop("out")
        if reference is None:
            reference = args
        assert args == reference
        for key,value in dict(k=8,listener="attn",seed=17,seeds=8,methods="canon",
                              timesteps=10000000,si=0,ratio=.8,fixed_speaker=-1,reward="sparse").items():
            assert args[key]==value,key
        d = obj["methods"]["canon"]
        f,c,i = [np.array(d[key]) for key in ("final","curve","mi")]
        assert (f.shape,c.shape,i.shape)==((8,9),(8,20,5),(8,20,3))
        assert all(np.isfinite(x).all() for x in (f,c,i))
        data[arm]=np.column_stack([f[:,1],f[:,3],f[:,1]-f[:,3],f[:,5],f[:,7],
                                   c[:,:,1].mean(1),(c[:,:,1]-c[:,:,3]).mean(1),i[:,-1]])
    return data

def report(folder):
    names = ["success","shuffled","use","cf_follow","swap_follow","avg_success","avg_use","GM","KM","ZM"]
    data=read(folder)
    with (folder/"seeds.csv").open("w",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["arm","slot",*names])
        for arm,x in data.items():
            print(arm,dict(zip(names,np.round(x.mean(0),4).tolist())))
            w.writerows([arm,s,*row] for s,row in enumerate(x))
    idx=np.random.default_rng(20261207).integers(0,8,(10000,8))
    with (folder/"effects.csv").open("w",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["contrast","metric","mean","lo","hi","positive_slots"])
        for left,right in [("replay","logged"),("replay","base"),("logged","base")]:
            diff=data[left]-data[right]
            bounds=np.percentile(diff[idx].mean(1),[2.5,97.5],axis=0)
            for j,key in enumerate(names):
                row=[left+"-"+right,key,diff[:,j].mean(),*bounds[:,j],int((diff[:,j]>0).sum())]
                w.writerow(row)
                if j==0: print(row[0],"success difference (pp) %.2f [%.2f, %.2f]" % tuple(100*np.array(row[2:5])))
if __name__=="__main__":
    report(Path(__file__).resolve().parent/"results")
