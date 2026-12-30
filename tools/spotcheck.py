"""Read-only bounded-cache spot check over saved 512-token experiments, n=80 per file.
No prefixscope code is imported. No model, service, new complete replay, or network.
"""
import gzip, json
from pathlib import Path
from collections import OrderedDict
from itertools import islice

import argparse
N=80
caps=(0,1,17,32,63,255,1024,8192,16384)

def read_observation(path):
    """Each complete coarse node gets a fresh integer. Keep only N oldest arrivals."""
    chosen={}
    with gzip.open(path,'rt') as handle:
        header,sz=handle.readline().strip().split()
        assert header=='prefixscope/1' and int(sz)==512
        path=[]
        next_node=1
        for line in handle:
            index,length,lcp=map(int,line.split())
            width=length//512
            assert lcp<=min(len(path),width)
            fresh=width-lcp
            path=path[:lcp]+list(range(next_node,next_node+fresh))
            next_node+=fresh
            if index<N: chosen[index]=(length,path)
    assert len(chosen)==N
    return [chosen[i] for i in range(N)]

def symbolic(rows,mode):
    """A page key is a triple of the complete parent, child discriminator and depth."""
    out=[]
    for i,(length,coarse_path) in enumerate(rows):
        pages=[]
        origin=0
        for child in coarse_path:
            for inside in range(1,33):
                if mode=='high' and inside<32:
                    pages.append((origin,0,inside))
                else:
                    pages.append((origin,child,inside))
            origin=child
        for inside in range(1,length%512//16+1):
            pages.append((origin,0 if mode=='high' else -1-i,inside))
        assert len(pages)==len(set(pages))==length//16
        out.append(pages)
    return out

def bounded(paths,limit):
    cache=OrderedDict()
    for keys in paths:
        hits=0
        for k in keys:
            if k not in cache:break
            hits+=1
        yield hits
        # All reads precede the commit. No stack-distance data structure.
        for k in reversed(keys[:limit]):
            cache[k]=None
            cache.move_to_end(k)
        while len(cache)>limit:
            cache.popitem(last=False)

def check(root):
    checked=0
    for name in ['thinking','traceA','traceB','coder','conversation','conversation-reverse','toolagent','toolagent-reverse']:
        key=name+'-512'
        obs=read_observation(root/'masked'/(key+'.pst.gz'))
        for mode in ['low','high']:
            paths=symbolic(obs,mode)
            with (root/'frozen'/(key+'-'+mode+'.jsonl')).open() as f:
                bands=[json.loads(row) for row in islice(f,N)]
            for c in caps:
                recorded=[sum(1 for a,b in chunks for r in range(a,b+1) if r<=c) for chunks in bands]
                measured=list(bounded(paths,c))
                if measured!=recorded:
                    raise AssertionError((key,mode,c,[(j,x,y) for j,(x,y) in enumerate(zip(measured,recorded)) if x!=y][:3]))
                checked+=N
            print(name,mode,'ok',len(paths),sum(map(len,paths)))
    print('checked',checked,'per-request endpoint-capacity combinations')
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    check(parser.parse_args().work)
