"""Build in a disposable checkout, preserving all outputs under .lab/."""
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
cache = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root/'.lab'
cache.mkdir(exist_ok=True, parents=True)
(root/'.lab').mkdir(exist_ok=True)
out = Path(tempfile.mkdtemp(dir=root/'.lab'))
print('Run directory',out,flush=True)
src = out/'src'
src.mkdir()
base = 'https://raw.githubusercontent.com/alibaba/clusterdata/3858992ca41bf92082e6d6522ddf0bebd14e838b/cluster-trace-gpu-v2023/csv/'
archive = 'https://codeload.github.com/hkust-adsl/kubernetes-scheduler-simulator/tar.gz/8f3d6417353c5083c6d56617f255fadd8dc306bc'
for name,expected in {
    'src.tgz':'cb365f95464499b10cf01c5248352bf6cc17dfc96df1360c238ed72407d067a7',
    'openb_node_list_gpu_node.csv':'2beca64b4d3dfa342036a34b56a495c6cef9225db836c81f541282cb1df320b5',
    'openb_pod_list_default.csv':'1ee7ed79c27a3b0861cda8ddba86a004c6aba904caafa329a76ae93ca63834a8',
    'openb_pod_list_gpuspec33.csv':'eca4f746db1e5b25864ad021b55ece3943e101a3ebd4574d09dcb95c46117652'
}.items():
    path=cache/name
    if not path.exists():
        subprocess.run(['curl','--retry','3','-fsSL',archive if name=='src.tgz' else base+name,'-o',path],check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('input hash mismatch '+name)
subprocess.run(['tar','-xzf',cache/'src.tgz','-C',src,'--strip-components=1'],check=True)
env=dict(os.environ,GOMAXPROCS='1',GOWORK='off',CGO_ENABLED='0',GOPROXY='off',OPENB=str(cache),GOFLAGS='')
def run(*cmd,**kwargs):
    log=subprocess.check_output(cmd,cwd=src,env=dict(env,**kwargs),text=True)
    print(log,flush=True)
    return log

run('go','version')
go=['go','test','-p','5','-mod=vendor','-vet=off','-buildvcs=false']
plugin='./pkg/simulator/plugin'
tests='NodeGpuShareFragAmountScore|GetGpuFragMilliByNodeResAndPodRes|NodeGpuShareFragAmount|NodeGpuShareFragAmountWithNonGpu|GpuPackingScorePlugin_Score'
def passed(log,tests):
    for name in tests.split('|'):
        if '--- PASS: Test'+name+' ' not in log:
            raise RuntimeError(name)
passed(run(*go,'-count=1','-v','-run','^Test('+tests+')$','./pkg/utils',plugin),tests)
for name in ('repair','oracle','challenge'):
    shutil.copy(root/(name+'_test.go'),src/plugin)
binary=out/'bench'
run(*go,'-c','-o',binary,plugin)
def suite(tests,**kw):
    passed(run(binary,'-test.v','-test.run','^Test('+tests+')$',**kw),tests)
suite('Independent|LastHostCounterexample|Return|CardCertificate')
for n,end in ((101,112),(201,204)):
    suite('Panel',FIRST=str(n),LAST=str(end),OUT=str(out/f'{n}.csv'))
for suffix,tag in [('', 'plans'),('.waves','waves')]:
    for trace in ('default','gpuspec33'):
        lines=[]
        for n in (101,201):
            header,*rows=(out/f'{n}.csv{suffix}').read_text().splitlines()
            lines.extend(l for l in rows if l.startswith(trace+','))
        (out/(trace+'-'+tag+'.csv')).write_text('\n'.join([header]+lines)+'\n')
for i,name in enumerate(('challenge','independent')):
    suite('Challenge',CHALLENGE=str(out/(name+'.csv')),INDEPENDENT=str(i))

def stable(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        if int(r.pop('ns'))<0:
            raise ValueError(path)
    return rows

suite('Validation',VALIDATE=str(out/'validation.csv'))
for name in ['challenge.csv','independent.csv','validation.csv']+[t+'-'+s+'.csv' for t in ('default','gpuspec33') for s in ('plans','waves')]:
    a,b=stable(root/name),stable(out/name)
    if a!=b:
        raise ValueError((name,len(a),len(b),next((i for i,p in enumerate(zip(a,b)) if p[0]!=p[1]),None)))
    print('MATCH except ns',name,len(a),flush=True)
subprocess.run([sys.executable,root/'analysis.py',out],check=True)
