"""Build and compare a separate TensorRT engine using the Jetson offline CLI."""
import argparse
from array import array
from datetime import datetime, timezone
import hashlib
import json
from math import isfinite
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(128*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def run_vectors(cli, engine, expected_sha, root, output):
    args = [str(cli),'vectors','--engine',str(engine),'--sha',expected_sha,
            '--input',str(root/'reference-inputs.bin'),'--output',str(output)]
    log = subprocess.check_output(args,text=True)
    match = re.search(r'\bvectors=(\d+) .*?\binference_p95_us=(\d+) inference_max_us=(\d+)',log)
    if match is None:
        raise ValueError('Offline vectors command did not report count and latency')
    return tuple(map(int,match.groups()))


def floats(path):
    result = array('f')
    result.frombytes(path.read_bytes())
    if sys.byteorder != 'little':
        result.byteswap()
    return result


def compare(expected_path, actual_path, samples, atol, rtol):
    expected, actual = floats(expected_path),floats(actual_path)
    if len(expected) != samples*6 or len(actual) != len(expected):
        raise ValueError('Expected exactly 256×6 float32 reference and TensorRT actions')
    if not all(map(isfinite,expected)) or not all(map(isfinite,actual)):
        raise ValueError('Non-finite action')
    errors = [abs(y-x) for x,y in zip(expected,actual)]
    if any(error > atol + rtol*abs(x) for x,error in zip(expected,errors)):
        raise ValueError(f'TensorRT reference mismatch: max absolute error {max(errors)}')
    return max(errors)


def verify(cli, root):
    subprocess.run(['sha256sum','--strict','-c','SHA256SUMS'],cwd=root,check=True)
    meta = json.loads((root/'interface.json').read_text())
    expected_sha = meta['onnx_sha256']
    if (expected_sha != 'e8238486635a4ca61f51fe1c9902c241a957108977ff653f3c484209335b096e'
            or meta['checkpoint_sha256'] != '3e4295c5a866106609eaae7943c95cbe5fa209649bde035085902d682f60aeb1'
            or meta['iterations'] != 6500):
        raise ValueError('Expected the pinned Jump v8 6500 package')
    model = root/'policy.onnx'
    if sha(model) != expected_sha or (root/'reference-inputs.bin').stat().st_size != 256*150*4:
        raise ValueError('Wrong model or input vectors')
    names = ('policy6500.engine','policy6500.engine.meta','tensorrt-actions.bin','export-check.json')
    if any((root/name).exists() for name in names):
        raise FileExistsError('Use a fresh stage; prior engine or verification exists')
    with TemporaryDirectory(prefix='.verify-',dir=root) as directory:
        work = Path(directory)
        engine = work/names[0]
        engine_meta = work/names[1]
        subprocess.run([str(cli),'convert','--onnx',str(model),'--engine',str(engine),
                        '--sha',expected_sha],check=True)
        built = dict(line.split('=',1) for line in engine_meta.read_text().splitlines())
        if (built['onnx_sha256'] != expected_sha or built['engine_sha256'] != sha(engine)
                or built['precision'] != 'FP32_no_TF32' or built['contract'] != '1767902'):
            raise ValueError('Unexpected converter output SHA, precision or engine loader contract')
        # Older convert binaries use the archived Jump 5200 PT tag for any explicit --sha.
        # Rebind only that metadata field after the ONNX and engine digests are checked.
        original_tag = built['checkpoint_sha256']
        built['checkpoint_sha256'] = meta['checkpoint_sha256']
        engine_meta.write_text(''.join(f'{k}={v}\n' for k,v in built.items()))
        actual = work/names[2]
        count,p95,worst = run_vectors(cli,engine,expected_sha,root,actual)
        if count != 256 or p95 <= 0 or worst < p95:
            raise ValueError('Incomplete vectors or invalid timing')
        error = compare(root/'reference-actions.bin',actual,count,meta['atol'],meta['rtol'])
        result = dict(passed=True,samples=count,p95_us=p95,max_us=worst,
                      tensorrt_max_abs_error=error,onnxruntime_max_abs_error=meta['max_abs_error'],
                      engine_meta=built,original_converter_checkpoint_tag=original_tag,
                      offline_cli_sha256=sha(cli),atol=meta['atol'],rtol=meta['rtol'],
                      checked_at=datetime.now(timezone.utc).isoformat(),serial_opened=False,
                      production_service_switched=False)
        (work/names[3]).write_text(json.dumps(result,indent=2)+'\n')
        for name in names:
            (work/name).rename(root/name)
        print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('offline_cli',type=Path,help='Existing jetson_rl binary with convert/vectors and --sha')
    args = parser.parse_args()
    verify(args.offline_cli.resolve(strict=True),Path(__file__).resolve().parent)
