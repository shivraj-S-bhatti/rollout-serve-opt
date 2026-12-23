"""From rollout-serve-opt 4ec9f7d, install zstandard, stage 2026-09-05.jsonl.zst
per docs/UPSTREAM_COMPARISON.md, then run python path/to/sweep.py > sweep.csv.
Uses only session metadata. The temporary slice is removed after packing."""
import sys,tempfile,csv,yaml,json
from pathlib import Path
sys.path[:0]=['scripts','src']
import run_harvard_upstream_eval as h
class Meter(h.InferenceSimulator):
 def _compute_turn_metrics(self,states,**kw):
  self.split=[]
  for bg in (False, True):
   subset=[s for s in states if (s.req.workload_class=='batch_docs')==bg]
   self.split.append(super()._compute_turn_metrics(states=subset,**kw).on_time_valid_turns if subset else 0)
  return super()._compute_turn_metrics(states=states,**kw)
hw=h.HardwareProfile.model_validate(yaml.safe_load(Path('configs/hardware/h100_8x_nvlink.yaml').read_text()))
with tempfile.TemporaryDirectory() as d:
 fit,_=h._extract_fit_sessions(Path('.artifacts/harvard_public/2026-09-05.jsonl.zst'),cache_jsonl=Path('.artifacts/upstream_eval/harvard_2026-09-05_fit32k_19sessions.jsonl'),max_prompt_tokens=32768,min_calls=2)
 transfer="--transfer" in sys.argv
 agent=h._pack_burst_sessions(fit[:len(fit)//2] if transfer else fit[len(fit)//2:],Path(d)/'trace.jsonl',burst_span_ms=45000,ttft_sla_ms=3000,itl_sla_ms=65)
assert len(agent)==(82 if transfer else 96)
writer=csv.writer(sys.stdout)
writer.writerow('mix seed n factor policy agent docs total borrows p99_ms hit'.split())
for heavy,n,seed,factor in [(False,12,101,1)]+[(True,n,seed,1) for seed in (101,102,103) for n in (0,12,24,36,48,60,72,84,96,108,120)]+[(True,n,101,f) for n in (12,60,120) for f in (.8,1.2)]:
 if transfer:
  if not heavy or factor!=1: continue
  seed+=100
 trace=sorted(agent+h._make_background_batch(count=n,span_ms=45000 if heavy else 55000,seed=seed,heavy=heavy),key=lambda r:(r.arrival_ms,r.request_id))
 model=hw.model_copy(deep=True)
 model.coeffs=model.coeffs.model_copy(update={'alpha_prefill_ms_per_tok':hw.coeffs.alpha_prefill_ms_per_tok*factor})
 for policy in h.build_borrowing_topologies():
  sim=Meter(model,policy)
  r=sim.run_detailed([q.model_copy(deep=True) for q in trace],closed_loop=True,sample_interval_ms=None)
  assert sum(sim.split)==r.turn_metrics.on_time_valid_turns
  writer.writerow(['heavy' if heavy else 'light',seed,n,factor,policy.name,*sim.split,sum(sim.split),r.borrowing.borrowed_requests,r.metrics.p99_ttft_ms,r.metrics.l1_prefix_hit_rate])
  sys.stdout.flush()
