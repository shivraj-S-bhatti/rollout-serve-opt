import time,sys,os,random,json,subprocess,platform
from pathlib import Path
def plan():
    rng=random.Random(310)
    for phase,shapes,n in [('warm',[(4,4096)],1),('fit',[(d,c) for d in (1,4,8) for c in (512,4096)],2),('fit',[(4,4096)],4),('holdout',[(4,2048)],4)]:
        for _ in range(n):
            order=shapes[:]
            rng.shuffle(order)
            for d,c in order:
                for p in rng.sample([0,512,1024,2048],4):
                    yield phase,d,c,p
def tokens(seed,n):
    rng=random.Random(seed)
    return [rng.randrange(1000,30000) for _ in range(n)]
def stagger(d,c,j):
    # FCFS and chunked prefill, 4,096 tokens per iteration
    width=4096//c
    return (d-1)//width - j//width

def main():
    import torch,vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine
    def emit(**row): print('RESULT '+json.dumps(row),flush=True)
    def smi():
        return subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw','--format=csv,noheader'],capture_output=True,text=True,timeout=4).stdout.strip()
    emit(type='manifest',gpu=smi(),vllm=vllm.__version__,torch=torch.__version__,python=platform.python_version(),cuda=torch.version.cuda)
    engine=LLMEngine.from_engine_args(EngineArgs(model='/model',max_model_len=4608,max_num_batched_tokens=4096,scheduling_policy="fcfs",max_num_seqs=12,enable_chunked_prefill=True,enable_prefix_caching=False,enforce_eager=True,seed=12,dtype='bfloat16',gpu_memory_utilization=0.82,disable_log_stats=True))
    scheduler=engine.engine_core.engine_core.scheduler
    schedule=scheduler.schedule
    history=[]
    def watch():
        s=schedule()
        history.append(dict(s.num_scheduled_tokens))
        return s
    scheduler.schedule=watch
    def params(n):return SamplingParams(temperature=0,ignore_eos=True,max_tokens=n,detokenize=False)
    for i,(phase,d,c,p) in enumerate(plan()):
        block=i//4
        if i%4==0:emit(type='clock',block=block,gpu=smi())
        assert not engine.has_unfinished_requests()
        pos=12 if phase=='holdout' else 8
        inc=[f'{i}-{j}' for j in range(d)]
        add=f'{i}-p'
        extra={'prompt_token_ids':tokens(8000+block,p)} if p else None
        sample=params(1)
        offset={key:stagger(d,c,j) for j,key in enumerate(inc)}
        lengths={key:c-pos-offset[key] for key in inc}
        for j,key in enumerate(inc):
            engine.add_request(key,{'prompt_token_ids':tokens(9000+block*20+j,lengths[key])},params(pos+3+offset[key]))
        sizes={k:0 for k in inc}
        while min(sizes.values())<pos:
            for r in engine.step():sizes[r.request_id]=len(r.outputs[0].token_ids)
            assert engine.has_unfinished_requests()
        contexts=[lengths[k]+sizes[k] for k in inc]
        assert contexts==[c]*d, (i,contexts)
        assert all(pos+3+offset[k]-sizes[k]>=2 for k in inc)
        torch.cuda.synchronize()
        before=time.perf_counter_ns()
        if p: engine.add_request(add,extra,sample)
        t=time.perf_counter_ns()
        out=engine.step()
        torch.cuda.synchronize()
        end=time.perf_counter_ns()
        counts=history[-1]
        returned={r.request_id:len(r.outputs[0].token_ids) for r in out}
        expected={k:1 for k in inc}
        if p:expected[add]=p
        clean=all(lengths[k]+returned.get(k,0)==c+1 for k in inc) and counts==expected and all(returned.get(k)==pos+1+offset[k] for k in inc) and (not p or returned.get(add)==1)
        while engine.has_unfinished_requests():
            for r in engine.step():returned[r.request_id]=len(r.outputs[0].token_ids)
        clean=clean and all(returned.get(k)==pos+3+offset[k] for k in inc)
        total=sum(sum(s.values()) for s in history)
        over=total-(d*(c+2)+p)
        emit(type='step',trial=i,block=block,phase=phase,context=c,decode_tokens=d,prefill_tokens=p,attn_quad_work=p*p/1e6,kv_read_gb=d*c*36864/1e9,contexts=contexts,scheduled=list(counts.values()),output_counts=list(returned.values()),extra_scheduled_tokens=over,valid=bool(clean and over==0),observed_step_ms=(end-t)/1e6,gap_ms=(end-before)/1e6,extra_ttft_ms=(end-before)/1e6 if p else None)
        history.clear()
if __name__=='__main__':main()
