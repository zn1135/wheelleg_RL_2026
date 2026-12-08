"""Prepare binary TensorRT vectors from the immutable exported NPZ, no training imports."""
import ast
import json
from pathlib import Path
import struct
import zipfile

root=Path(__file__).resolve().parent/'model'
arrays={}
with zipfile.ZipFile(root/'reference-vectors-256.npz') as z:
    for member in z.namelist():
        data=z.read(member)
        if data[:6]!=b'\x93NUMPY':raise ValueError('Not a NumPy array')
        major=data[6];fmt='<H' if major==1 else '<I';n=struct.calcsize(fmt)
        length=struct.unpack_from(fmt,data,8)[0]
        header=ast.literal_eval(data[8+n:8+n+length].decode('latin1'))
        arrays[Path(member).stem]={'header':header,'data':data[8+n+length:]}
print(json.dumps({k:v['header'] for k,v in arrays.items()},indent=2))
required={'obs':(256,25),'obs_history':(256,125),'actions':(256,6)}
for key,shape in required.items():
    h=arrays[key]['header']
    if tuple(h['shape'])!=shape or h['descr'] not in ('<f4','=f4') or h['fortran_order']:raise ValueError('Unexpected reference layout '+key)
    if len(arrays[key]['data'])!=shape[0]*shape[1]*4:raise ValueError('Truncated array')
inputs=b''.join(arrays['obs']['data'][i*100:(i+1)*100]+arrays['obs_history']['data'][i*500:(i+1)*500] for i in range(256))
(root/'reference-inputs.bin').write_bytes(inputs)
(root/'reference-actions.bin').write_bytes(arrays['actions']['data'])
print('Prepared 256 x 150 input floats and 256 x 6 expected actions')
