"""A deliberately serial non-preemptive event model for plate 04. Python 3.10+."""
from heapq import heappop, heappush
from itertools import count
import argparse

def replay(route, pause=30, busy=40, emit=False):
    events, seq = [], count()
    free = {'A': busy, 'B': 0}
    deadlines = {'R': 130, 'S': 70}
    results = {}
    def push(t, event, job):
        heappush(events, (t, next(seq), event, job))
    push(0,'ARRIVE','R')
    push(20,'PARENT_DONE','S')
    while events:
        t, _, ev, job = heappop(events)
        if ev == 'PARENT_DONE':
            push(t+pause,'ARRIVE',job)
        elif ev == 'ARRIVE':
            gpu = route if job == 'R' else 'A'
            prefill, decode = ((20 if gpu == 'A' else 100),20) if job=='R' else (5,5)
            start = max(t,free[gpu])
            free[gpu] = start+prefill+decode
            push(start,'START',job)
            push(start+prefill,'TOKEN',job)
            push(free[gpu],'DONE',job)
        elif ev=='DONE':
            results[job]=t
        if emit:
            print(f'{t:4d}  {job}  {ev:<12}   reserved through {free}')
    return results, sum(t<=deadlines[j] for j,t in results.items())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pause',type=int,default=30)
    p.add_argument('--busy',type=int,default=40)
    args=p.parse_args()
    if min(args.pause,args.busy)<0: p.error('Times must be nonnegative')
    assert replay('A')==({'R':80,'S':90},1)
    assert replay('B')==({'S':60,'R':120},2)
    for worker in 'AB':
        print('Route R to',worker)
        print('Finish times and on-time count:',replay(worker,args.pause,args.busy,True))
