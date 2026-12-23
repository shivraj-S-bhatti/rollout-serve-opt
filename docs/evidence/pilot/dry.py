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
