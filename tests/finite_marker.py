"""Every small partition, every capacity. Test the extra marker for fixed answers.

p=3 including empty requests and 0,1,2 remaining tokens. The expected answer
uses an ordinary list cache, read until first miss, then touch one page at a
time deepest-first so shallower pages survive eviction. No rank calculation.
"""
from collections import Counter
from itertools import product
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path[:0] = [str(BASE), str(ROOT)]
import probe_oracle as o
from prefixscope import ranks, hit_pages
from prefixscope.checkpoint import answered

def explicit(tree, lengths):
    paths=[[(d,mask) for d,level in enumerate(tree[1:],1)
            for mask in level if mask & (1 << i)] for i in range(len(lengths))]
    result = []
    for cap in range(1+sum(lengths)):
        cache = []
        for row in paths:
            count = 0
            for node in row:
                if node not in cache:
                    break
                count += 1
            result.append(count)
            for node in row[::-1]:
                if node in cache:
                    cache.remove(node)
                cache.insert(0,node)
                if len(cache)>cap:
                    cache.pop()
    return result

def run(lengths,g,stats):
    p=3
    n=len(lengths)
    cases={}
    multiplicity = Counter()
    residue=[(i+sum(lengths))%p for i in range(n)]
    total=[p*m+r for m,r in zip(lengths,residue)]
    stats["vectors"]+=1
    for tree in o.trees(lengths):
        stats["hidden_trees"]+=1
        data=explicit(tree,lengths)
        obs=tree[::g]
        for q in range(1,max(lengths)+g+1):
            if q%g==0: continue
            key=(obs,q,tree[q] if q<len(tree) else ())
            multiplicity[key] += 1
            if key in cases:
                a,b=cases[key]
                for ix,v in enumerate(data):
                    if v<a[ix]: a[ix]=v
                    if v>b[ix]: b[ix]=v
            else:
                cases[key]=data[:], data[:]
    stats["nonunique_answers"] += sum(count > 1 for count in multiplicity.values())
    stats["completion_depth_pairs"] += sum(multiplicity.values())
    for (obs,q,marker),ends in cases.items():
        events=o.as_requests(lengths,obs,g)
        for i,row in enumerate(events):
            row['input_length']=total[i]
            row['timestamp']=0
            if total[i]%(p*g) and ((q+i)%2==0):
                row['hash_ids'].append((1<<64)-1)
                stats['ignored_tail_id']+=1
            if lengths[i]>=q:
                row['checkpoint_id']=next(m for m in marker if m & (1<<i))
        # Reverse ties should restore the original request order.
        result=answered(events[::-1],g*p,p,q,order='reverse-ties')
        stats["observed_answers"]+=1
        if not marker: stats['too_deep']+=1
        for reserve in (False, True):
            maxhit=[max(l-int(reserve and r==0),0) for l,r in zip(lengths,residue)]
            for side,(t,expected) in enumerate(zip(result,ends)):
                actual=list(ranks(t,reserve_last=reserve))
                for ix,v in enumerate(expected):
                    cap,i=divmod(ix,n)
                    want=min(v,maxhit[i])
                    got=hit_pages(actual[i],cap)
                    if got!=want:
                        raise AssertionError(dict(lengths=lengths,g=g,events=events,q=q,marker=marker,
                                                  capacity=cap,request=i,end=side,reserve=reserve,got=got,want=want))
                stats["per_row_endpoint_comparisons"]+=len(expected)
if __name__=='__main__':
    c=Counter()
    for g in (2,3,4):
        for lengths in product(range(5),repeat=3):
            run(lengths,g,c)
    for g,vec in [(2,(3,4,2,4)),(3,(4,6,5,6)),(4,(4,3,6,5)),(5,(10,8,7,9))]:
        run(vec,g,c)
    print(json.dumps(c,sort_keys=True))
