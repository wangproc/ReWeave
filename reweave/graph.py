"""Event-independent short segment formation and candidate graph.

No GT. Fixed chunking exposes wrong within-track connections to reassignment.
Existing IDs are a removable prior, not an immutable constraint.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from .io import read_rows
from .matching import iou_matrix


def extract(path, bank, span=5):
    with np.load(Path(bank)/(path.stem+'.npz'),allow_pickle=False) as a:data={k:a[k] for k in a.files}
    grouped=defaultdict(list);scene={}
    for f,rows in read_rows(path).items():
        scene[f]={r.object_id:r.box for r in rows};ids=np.flatnonzero(data['frames']==f)
        sim=iou_matrix(np.stack([r.box for r in rows]),data['boxes'][ids]);sim[np.array([r.class_id for r in rows])[:,None]!=data['classes'][ids][None]]=0
        for i,r in enumerate(rows):grouped[r.object_id].append((r,int(ids[sim[i].argmax()])))
    parts=[]
    for identity,pairs in sorted(grouped.items()):
        pairs.sort(key=lambda p:p[0].frame_id);part=[]
        for pair in pairs:
            if part and (pair[0].frame_id-part[0][0].frame_id>=span or pair[0].frame_id-part[-1][0].frame_id>1):parts.append(part);part=[]
            part.append(pair)
        if part:parts.append(part)
    segments=[]
    for pairs in parts:
        rows=[r for r,j in pairs];ids=[j for r,j in pairs];boxes=np.stack([r.box for r in rows]);frames=np.array([r.frame_id for r in rows])
        sizes=np.maximum(boxes[:,2:]-boxes[:,:2],1);diag=np.linalg.norm(sizes,axis=1).mean();features={}
        for name in ('embedding','aps','dvs'):
            value=data[name][ids].astype(np.float32).mean(0);features[name]=value/max(np.linalg.norm(value),1e-8)
        velocity=(boxes[-1]-boxes[0])/max(frames[-1]-frames[0],1)
        segments.append({'rows':rows,'parent':rows[0].object_id,'start':int(frames[0]),'end':int(frames[-1]),
            'first':boxes[0],'last':boxes[-1],'velocity':velocity,'diag':diag,'class':rows[0].class_id,
            'p':float(data['probability'][ids].mean()),'quality':float(data['quality'][ids].mean()),**features})
    return segments,scene


def edges(segments,maxgap=10):
    pairs=[];features=[];starts=defaultdict(list)
    for i,s in enumerate(segments):starts[s['start']].append(i)
    # Each column is one candidate new short segment; explicit null added later.
    for i,a in enumerate(segments):
        for gap in range(1,maxgap+1):
            for j in starts.get(a['end']+gap,[]):
                b=segments[j]
                if a['class']!=b['class']:continue
                scale=max((a['diag']+b['diag'])/2,1);move=(b['first']-a['last']).reshape(2,2).mean(0)/scale
                if np.linalg.norm(move)>min(4,.6*gap+.5):continue
                pred=a['last']+a['velocity']*gap
                forward=(b['first']-pred).reshape(2,2).mean(0)/scale
                backward=(b['first']-a['last']-b['velocity']*gap).reshape(2,2).mean(0)/scale
                box_iou=float(iou_matrix(a['last'][None],b['first'][None])[0,0]);pred_iou=float(iou_matrix(pred[None],b['first'][None])[0,0])
                size=np.log(np.maximum(b['first'][2:]-b['first'][:2],1)/np.maximum(a['last'][2:]-a['last'][:2],1))
                cos=[np.dot(a[name],b[name]) for name in ('embedding','aps','dvs')]
                features.append(np.r_[gap,move,np.linalg.norm(move),forward,np.linalg.norm(forward),backward,np.linalg.norm(backward),size,
                    box_iou,pred_iou,cos,a['p'],b['p'],a['quality'],b['quality'],len(a['rows']),len(b['rows']),a['class']==3,
                    a['parent']==b['parent']].astype(np.float32));pairs.append((i,j))
    return np.array(pairs,np.int32).reshape(-1,2),np.array(features,np.float32).reshape(-1,25)
