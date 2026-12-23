import json,sys,statistics as st
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('../../../src').resolve()))
from inference.calibration import StepObservation,fit_latency_coeffs
data=[json.loads(l) for l in Path('capture.jsonl').read_text().splitlines()]
steps=[r for r in data if r['type']=='step']
print(len(steps),'steps',sum(r['valid'] for r in steps),'valid')
assert len(steps)==84
clean={i for i in range(21) if sum(r['valid'] for r in steps if r['block']==i)==4}
g=[r for r in steps if r['block'] in clean]
def vector(r):return [1.,r['prefill_tokens'],r['attn_quad_work'],r['decode_tokens'],r['kv_read_gb']]
train=[r for r in g if r['phase']=='fit']
test=[r for r in g if r['phase']=='holdout']
assert np.linalg.matrix_rank([vector(r) for r in train])==5
def ms(r):return r['observed_step_ms']
coeff,stats=fit_latency_coeffs([StepObservation(**{k:r[k] for k in StepObservation.model_fields}) for r in train],source_label='l4_qwen3b_eager_screen')
v=[coeff.alpha_0_ms,coeff.alpha_prefill_ms_per_tok,coeff.alpha_attn_quad_ms,coeff.alpha_decode_ms_per_tok,coeff.alpha_kv_ms_per_gb]
print(coeff,stats)
mean=st.mean(map(ms,train))
predict=lambda r:float(np.dot(vector(r),v))
mape=lambda f:100*st.median(abs(f(r)-ms(r))/ms(r) for r in test)
print('heldout',mape(predict),'constant',mape(lambda r:mean))
summary={'fit':coeff.model_dump(),'train_stats':stats,'heldout_median_ape':mape(predict),'constant_median_ape':mape(lambda r:mean),'excluded_blocks':sorted(set(range(21))-clean),'cells':[]}
for phase in ['fit','holdout']:
 for p in (0,512,1024,2048):
  rows=[r for r in g if r['phase']==phase and r['decode_tokens']==4 and r['context']==(4096 if phase=='fit' else 2048) and r['prefill_tokens']==p]
  ctrl={r['block']:ms(r) for r in g if not r['prefill_tokens']}
  out=dict(phase=phase,p=p,n=len(rows),step=st.median(map(ms,rows)),gap=st.median(r['gap_ms'] for r in rows),above=sum(r['gap_ms']>65 for r in rows),paired=st.median(ms(r)-ctrl[r['block']] for r in rows),fitted=predict(rows[0]))
  summary['cells'].append(out)
  print(out)
Path('summary.json').write_text(json.dumps(summary,indent=2))
# Narrow control: nearest upper context at fixed decode count and injected length.
# This baseline reuses a measured point, so it tests the need for interpolation.
lookup={p:st.median(ms(r) for r in train if r['context']==4096 and r['decode_tokens']==4 and r['prefill_tokens']==p) for p in [0,512,1024,2048]}
summary['posthoc_lookup_median_ape']=mape(lambda r:lookup[r['prefill_tokens']])
summary['errors_by_length']={p:100*st.median(abs(predict(r)-ms(r))/ms(r) for r in test if r['prefill_tokens']==p) for p in lookup}
summary['median_prediction_error_ms']=st.median(predict(r)-ms(r) for r in test)
Path('summary.json').write_text(json.dumps(summary,indent=2))
