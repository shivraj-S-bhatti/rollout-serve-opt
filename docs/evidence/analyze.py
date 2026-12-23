import csv
from pathlib import Path
rows=list(csv.DictReader((Path(__file__).parent/'sweep.csv').open()))
assert len(rows)==160
runs=[rows[i:i+4] for i in range(0,len(rows),4)]
for b in runs:
 for r in b: assert int(r['agent'])+int(r['docs'])==int(r['total'])
grid=runs[1:34]
def report(w=1,docfloor=0):
 def score(r):
  return int(r['agent'])*w+int(r['docs']) if int(r['docs'])>=docfloor*int(r['n']) else 0
 M=[[score(r) for r in b] for b in grid]
 totals=list(map(sum,zip(*M)))
 print('weights',w,docfloor,totals,'best per n',sum(max(map(sum,zip(*M[j::11]))) for j in range(11)),'perfect',sum(map(max,M)))
 for j in (5,6,10):print(j*12, list(map(sum,zip(*M[j::11]))))
report()
report(5)
report(1,.90)
for j in range(11):
 print(j*12,[max(map(lambda r:int(r['total']),b)) for b in grid[j::11]],list(map(sum,zip(*[[int(r['total']) for r in b] for b in grid[j::11]]))))
pol=['Fixed','Overflow','Guarded','Shared']
def best(m):return max(range(4),key=m.__getitem__)
def examine(grid,other,w):
 def mat(g):return [[int(r['agent'])*w+int(r['docs']) for r in b] for b in g]
 m=mat(grid)
 choose=[best(list(map(sum,zip(*m[j::11])))) for j in range(11)]
 print('rule',choose)
 for test in [m,mat(other)]:
  print('fixed',list(map(sum,zip(*test))),'oracle',sum(map(max,test)))
  for offset in [-2,-1,0,1,2]:
   pred=[b[choose[max(0,min(10,i%11+offset))]] for i,b in enumerate(test)]
   print('offset',offset,sum(pred),'wrong',sum(a<max(b) for a,b in zip(pred,test)))
  print('per load',[list(map(sum,zip(*test[j::11]))) for j in range(11)])
t=list(csv.DictReader((Path(__file__).parent/'transfer.csv').open()))
assert len(t)==132
other=[t[i:i+4] for i in range(0,len(t),4)]
for w in [1,5]:examine(grid,other,w)
