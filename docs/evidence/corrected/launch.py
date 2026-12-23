import modal
from pathlib import Path
app=modal.App('inf-d-step-check')
image=(modal.Image.debian_slim(python_version='3.11').apt_install('libgomp1','libnuma1')
       .pip_install('vllm==0.11.0','transformers==4.56.2','huggingface-hub==0.35.3','numpy==2.2.6','setuptools<81')
       .env({'VLLM_ENABLE_V1_MULTIPROCESSING':'0','VLLM_USE_V1':'1','VLLM_NO_USAGE_STATS':'1','HF_HUB_DISABLE_XET':'1','OMP_NUM_THREADS':'2','VLLM_LOGGING_LEVEL':'WARNING'})
       .run_commands("""python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-3B-Instruct',revision='aa8e72537993ba99e69dfaafa59ed015b17504d1',local_dir='/model',allow_patterns=['*.json','*.safetensors','*.txt'])" """)
       .add_local_file('worker.py','/opt/worker.py'))
@app.function(image=image,gpu='L4',cpu=4,memory=16384,timeout=900,max_containers=1,scaledown_window=2,single_use_containers=True,include_source=True)
def run():
    import subprocess,sys
    p=subprocess.Popen(['timeout','-k','5','720',sys.executable,'-u','/opt/worker.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in p.stdout:
        if line.startswith('RESULT '):yield line[7:].strip()
        else:print(line.rstrip(),flush=True)
    if p.wait():raise RuntimeError('Worker exited '+str(p.returncode))
@app.local_entrypoint()
def main():
    with Path('capture.jsonl').open('x') as f:
        for line in run.remote_gen():
            f.write(line+'\n');f.flush()
            print(line,flush=True)
