"""Retrospective segment evidence. Feature generation never opens annotation files."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from .matching import iou_matrix
from .io import read_rows


def extract(path, bank):
    with np.load(Path(bank)/(path.stem+'.npz'),allow_pickle=False) as a:data={k:a[k] for k in a.files}
    grouped=defaultdict(list)
    for f,rows in read_rows(path).items():
        ids=np.flatnonzero(data['frames']==f)
        sim=iou_matrix(np.stack([r.box for r in rows]),data['boxes'][ids])
        sim[np.array([r.class_id for r in rows])[:,None]!=data['classes'][ids][None]]=0
        for i,r in enumerate(rows):
            j=int(ids[sim[i].argmax()]);grouped[r.object_id].append((r,j,float(sim[i].max())))
    segments=[]
    for identity,pairs in sorted(grouped.items()):
        pairs.sort(key=lambda t:t[0].frame_id);rows=[r for r,j,s in pairs];ids=[j for r,j,s in pairs]
        frames=np.array([r.frame_id for r in rows]);boxes=np.stack([r.box for r in rows]);centers=(boxes[:,:2]+boxes[:,2:])/2
        sizes=np.maximum(boxes[:,2:]-boxes[:,:2],1);diag=np.linalg.norm(sizes,axis=1)
        steps=np.maximum(np.diff(frames),1);speed=np.linalg.norm(np.diff(centers,axis=0),axis=1)/steps if len(rows)>1 else np.zeros(1)
        p=data['probability'][ids];quality=data['quality'][ids];raw=data['detector_score'][ids]
        descriptors=[];agreement=[]
        for name in ('embedding','aps','dvs'):
            values=data[name][ids].astype(np.float32);values/=np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-8)
            mean=values.mean(0);agreement.append(float(np.linalg.norm(mean)));mean/=max(np.linalg.norm(mean),1e-8);descriptors.append(mean)
        duration=frames[-1]-frames[0]+1
        stats=np.array([np.log1p(len(rows)),np.log1p(duration),len(rows)/duration,p.mean(),p.std(),np.min(p),np.max(p),
            quality.mean(),quality.std(),raw.mean(),raw.std(),np.log(sizes[:,0]).mean(),np.log(sizes[:,1]).mean(),
            np.log(sizes[:,0]).std(),np.log(sizes[:,1]).std(),speed.mean()/max(diag.mean(),1),speed.std()/max(diag.mean(),1),
            *agreement,float(rows[0].class_id==3),float(np.mean([s for r,j,s in pairs])),
            centers[:,0].mean()/346,centers[:,1].mean()/260],np.float32)
        k=min(5,len(rows));headvelocity=(boxes[k-1]-boxes[0])/max(frames[k-1]-frames[0],1)
        tailvelocity=(boxes[-1]-boxes[-k])/max(frames[-1]-frames[-k],1)
        segments.append({'identity':identity,'rows':rows,'stats':stats,'q':descriptors[0],'aps':descriptors[1],'dvs':descriptors[2],
                         'head_velocity':headvelocity,'tail_velocity':tailvelocity,'diag':diag.mean()})
    return segments


def edges(segments,maxgap=30):
    pairs=[];values=[]
    for i,a in enumerate(segments):
        ra=a['rows']
        for j,b in enumerate(segments):
            rb=b['rows'];gap=rb[0].frame_id-ra[-1].frame_id
            if not 0<gap<=maxgap or ra[-1].class_id!=rb[0].class_id:continue
            ba,bb=ra[-1].box,rb[0].box;diag=max((a['diag']+b['diag'])/2,1)
            move=(bb-ba).reshape(2,2).mean(0)/diag
            forward=(bb-ba-a['tail_velocity']*gap).reshape(2,2).mean(0)/diag
            backward=(bb-ba-b['head_velocity']*gap).reshape(2,2).mean(0)/diag
            if np.linalg.norm(move)>min(5,gap*.8+.4):continue
            size=np.log(np.maximum(bb[2:]-bb[:2],1)/np.maximum(ba[2:]-ba[:2],1))
            cos=[float(np.dot(a[name],b[name])) for name in ('q','aps','dvs')]
            x=np.r_[gap,move,np.linalg.norm(move),forward,np.linalg.norm(forward),backward,np.linalg.norm(backward),size,cos,
                    a['stats'],b['stats']].astype(np.float32)
            pairs.append((i,j));values.append(x)
    return pairs,np.array(values,np.float32)
