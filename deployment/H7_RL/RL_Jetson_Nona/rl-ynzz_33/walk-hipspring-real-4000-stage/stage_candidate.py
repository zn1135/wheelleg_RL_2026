"""Build/validate a separate Jetson candidate; production activation is an explicit mode."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import time
import zlib
import sys

ROOT=Path('/home/imca/rl-ynzz_33');OLD=ROOT/'walk-a0dr100-3000-stage';STAGE=ROOT/'walk-hipspring-real-4000-stage'
UNIT='jetson-rl-external-4000.service'
DROP=Path('/etc/systemd/system')/(UNIT+'.d')/'zzz-walk-hipspring-model4000.conf'
NEW_ONNX='6ba381ee05e7e143d3ea2893d1e77cd47ac0048e11f8bf14922a18d9b61dbdc0'
NEW_PT='02db3276742e1433101ed6798d19313e9d2e98166ba9523e8d1109ab688c6c71'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,value):(STAGE/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
def run(args):
    r=subprocess.run(args,text=True,capture_output=True)
    if r.returncode:
        sys.stderr.write(r.stdout+r.stderr)
        raise subprocess.CalledProcessError(r.returncode,args)
    if r.stderr:sys.stderr.write(r.stderr)
    return r.stdout

def prepare():
    assert sha(STAGE/'model/policy.onnx')==NEW_ONNX
    if (STAGE/'deployment').exists():raise RuntimeError('Candidate source exists; inspect instead of overwriting')
    expected=json.loads((STAGE/'baseline-source-hashes.json').read_text())
    for name,digest in expected.items():
        if sha(OLD/name)!=digest:raise RuntimeError('Running baseline snapshot differs: '+name)
    shutil.copytree(OLD/'deployment',STAGE/'deployment')
    shutil.copytree(OLD/'scripts',STAGE/'scripts')
    src=STAGE/'deployment/jetson_rl/src'
    model=src/'model.hpp';text=model.read_text()
    for before,after in [('b96304ec2ee8e7f24cb85af3d75d42f3e021a9bc95c782f74cab75246b327bb6',NEW_PT),('5ec19942a4aaf8231ac62a0ab88abd9f44ad333a9c7f333969f643040a7ed2ea',NEW_ONNX)]:
        assert text.count(before)==1;text=text.replace(before,after)
    model.write_text(text)
    main=src/'main.cpp';text=main.read_text();assert text.count('jumping ? 5200u : 3000u')==1
    main.write_text(text.replace('jumping ? 5200u : 3000u','jumping ? 5200u : 4000u'))
    assert sha(src/'jump_switch.hpp')==sha(OLD/'deployment/jetson_rl/src/jump_switch.hpp')
    launcher=(OLD/'run-model3000.sh').read_text()
    for before,after in [(str(OLD/'build/jetson_rl'),str(STAGE/'build/jetson_rl')),(str(OLD/'model/policy3000.engine'),str(STAGE/'model/policy4000.engine')),('prefix=a0dr100-model3000','prefix=hipspring-real-model4000')]:
        assert before in launcher;launcher=launcher.replace(before,after)
    (STAGE/'run-model4000.sh').write_text(launcher)
    run(['bash','-n',str(STAGE/'run-model4000.sh')])
    check=(OLD/'check_model3000_usb.py').read_text()
    check=check.replace('/walk-a0dr100-3000-stage/build/jetson_rl','/walk-hipspring-real-4000-stage/build/jetson_rl').replace('/walk-a0dr100-3000-stage/model/policy3000.engine','/walk-hipspring-real-4000-stage/model/policy4000.engine').replace('models[-1] == 3000','models[-1] == 4000')
    ast.parse(check);(STAGE/'check_model4000_usb.py').write_text(check)
    save('candidate-source.json',{'baseline_source_hashes':expected,'unchanged_jump_header_sha256':sha(src/'jump_switch.hpp'),'changed_behavior':['WALK model identity and model log label only'],'old_production_untouched':True})
    print('Prepared4000 candidate, baseline and Jump preserved',flush=True)

def build():
    print(run(['cmake','-S',str(STAGE/'deployment/jetson_rl'),'-B',str(STAGE/'build'),'-DCUDAToolkit_ROOT=/usr/local/cuda']),flush=True)
    print(run(['cmake','--build',str(STAGE/'build'),'-j2']),flush=True)

def checks():
    result=run([str(STAGE/'build/jetson_core_check')])
    (STAGE/'core-validation.passed').write_text(result)
    print(result,flush=True)
    result=run(['python3',str(STAGE/'check_model4000_usb.py')])
    (STAGE/'usb-validation.passed').write_text(result)
    print(result,flush=True)

def preflight():
    processes=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:args=(p/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if args and args[0].endswith(b'/jetson_rl') and b'--log-dir' in args:
            args=[x.decode() for x in args if x];processes.append((int(p.name),args))
    if len(processes)!=1:raise RuntimeError('Expected one production inference process')
    production_args=processes[0][1]
    if production_args[0]!=str(OLD/'build/jetson_rl') or '--engine' not in production_args or production_args[production_args.index('--engine')+1]!=str(OLD/'model/policy3000.engine'):
        raise RuntimeError('Production is not the verified model3000 baseline; inspect before activation')
    pid,args=processes[0];directory=Path(args[args.index('--log-dir')+1]);now=time.monotonic_ns()//1000
    files=sorted([*directory.glob('records-*.bin'),*directory.glob('records-*.partial')],key=lambda p:p.stat().st_mtime_ns)[-2:]
    b=bytearray();samples=[]
    for file in files:
        size=file.stat().st_size
        with file.open('rb') as f:
            while f.tell()+16<=size:
                kind,n,stamp=struct.unpack('<IIQ',f.read(16))
                if n>1048576:raise ValueError('Invalid logger record')
                if f.tell()+n>size:break
                if kind!=1 or stamp<now-4_000_000:f.seek(n,1);continue
                b.extend(f.read(n))
                while True:
                    at=b.find(b'JRL2')
                    if at<0:
                        if len(b)>3:del b[:-3]
                        break
                    if at:del b[:at]
                    if len(b)<32:break
                    length=struct.unpack_from('<H',b,6)[0]+36
                    if length>4096 or b[4]!=2:del b[0];continue
                    if len(b)<length:break
                    raw=bytes(b[:length]);del b[:length]
                    if zlib.crc32(raw[:-4])!=struct.unpack_from('<I',raw,length-4)[0]:raise ValueError('Live CRC error')
                    if raw[5]==5 and length==276:
                        flags,fault=struct.unpack_from('<II',raw,32);torque=struct.unpack_from('<6f',raw,32+216)
                        samples.append({'stamp':stamp,'flags':flags,'fault':fault,'torque':torque,'board_us':struct.unpack_from('<Q',raw,24)[0]})
    recent=samples[-20:]
    safe=len(recent)==20 and now-recent[-1]['stamp']<2_500_000 and all(not(x['flags']&(1|2|128)) and all(math.isfinite(v) and abs(v)<1e-6 for v in x['torque']) for x in recent)
    report={'safe_to_switch':safe,'pid':pid,'log_dir':str(directory),'recent_samples':len(recent),'last':recent[-1] if recent else None}
    save('last-preflight.json',report)
    if not safe:raise RuntimeError('H7 is not freshly confirmed disabled with zero torque: '+json.dumps(report))
    return report

def verify():
    expected=(STAGE/'model/reference-actions.bin').read_bytes();actual=(STAGE/'model/tensorrt-actions.bin').read_bytes()
    assert len(actual)==len(expected)==256*6*4
    x=struct.unpack('<1536f',expected);y=struct.unpack('<1536f',actual)
    error=[abs(a-b) for a,b in zip(x,y)]
    assert all(math.isfinite(v) for v in y)
    assert all(e<=2e-5+1e-5*abs(v) for e,v in zip(error,x))
    meta=dict(line.split('=',1) for line in (STAGE/'model/policy4000.engine.meta').read_text().splitlines())
    assert meta['checkpoint_sha256']==NEW_PT and meta['onnx_sha256']==NEW_ONNX
    assert meta['engine_sha256']==sha(STAGE/'model/policy4000.engine')
    report={'samples':256,'max_abs_error':max(error),'mean_abs_error':sum(error)/len(error),'atol':2e-5,'rtol':1e-5,'binary_sha256':sha(STAGE/'build/jetson_rl'),'engine_meta':meta}
    save('vector-validation.json',report);print(json.dumps(report))

def activate():
    assert (STAGE/'vector-validation.json').exists() and (STAGE/'usb-validation.passed').exists() and (STAGE/'core-validation.passed').exists()
    before=preflight();save('activation-before.json',before)
    if DROP.exists():raise RuntimeError('Drop-in already exists; refusing to overwrite')
    config=STAGE/'model4000.conf';config.write_text('[Service]\nExecStart=\nExecStart=/bin/bash '+str(STAGE/'run-model4000.sh')+' usb-STMicroelectronics_STM32_Virtual_ComPort_386F33613134-if00\n')
    run(['sudo','-n','install','-m','644',str(config),str(DROP)])
    try:
        run(['sudo','-n','systemctl','daemon-reload'])
        preflight()
        run(['sudo','-n','systemctl','restart',UNIT])
        time.sleep(4)
        active=run(['systemctl','is-active',UNIT]).strip()
        if active!='active':raise RuntimeError('New service not active')
    except Exception:
        save('activation-failure.json',{'requested_model':4000,'automatic_rollback':False,
            'state':'preserve4000 selection and report failure; operator decides any rollback'})
        raise
    save('activation.json',{'service':UNIT,'drop_in':str(DROP),'new_binary_sha256':sha(STAGE/'build/jetson_rl'),'model':4000,'physical_test':'pending operator test','rollback':'remove only '+str(DROP)+' then daemon-reload and restart the same service'})
    print('Candidate activated; verify process identity and H7 logs before operator test')

p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','build','checks','preflight','verify-vectors','activate']);a=p.parse_args()
if a.mode=='prepare':prepare()
elif a.mode=='build':build()
elif a.mode=='checks':checks()
elif a.mode=='preflight':print(json.dumps(preflight()))
elif a.mode=='verify-vectors':verify()
else:activate()
