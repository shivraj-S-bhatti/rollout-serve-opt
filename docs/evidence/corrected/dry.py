from worker import plan,tokens
from collections import Counter
from pathlib import Path
from hashlib import sha256
import launch
a=list(plan())
assert Counter(x[0] for x in a)=={'warm':4,'fit':64,'holdout':16}
for k in range(0,len(a),4):
 assert {r[3] for r in a[k:k+4]}=={0,512,1024,2048}
 assert len(set(r[:3] for r in a[k:k+4]))==1
assert all(p+d<=4096 and c+3<=4608 and d<=8 for _,d,c,p in a)
assert all(1000<=i<30000 for i in tokens(909,4096))
for f in ['design.md','worker.py','launch.py']:print(sha256(Path(f).read_bytes()).hexdigest(),f)
print('PASS',len(a),'scheduled trials')
from worker import stagger
for phase,d,c,p in a:
 pos=12 if phase=='holdout' else 8
 ks=[stagger(d,c,j) for j in range(d)]
 lengths=[c-pos-k for k in ks]
 if max(ks)==0: assert sum(lengths)<=4096
 remain=lengths[:]
 made=[0]*d
 while min(made)<pos:
  budget=4096
  for j in range(d):
   if remain[j]:
    q=min(remain[j],budget)
    budget-=q
    remain[j]-=q
    if remain[j]==0:made[j]+=1
   elif budget and made[j]<pos+3+ks[j]:
    made[j]+=1
    budget-=1
 assert all(pos+3+k-g>=2 for k,g in zip(ks,made))
 assert [u+v for u,v in zip(lengths,made)]==[c]*d
 assert all(x==pos+k for x,k in zip(made,ks))
print('PASS all incumbent schedule and occupancy invariants')
