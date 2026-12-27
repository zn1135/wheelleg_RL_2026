"""Synthetic time and camera, actual v55 headers, ORT on local CPU, no vehicle IO."""
from pathlib import Path
import subprocess
import sys
import numpy as np
import onnxruntime as ort
folder=Path(sys.argv[1])
ref=np.load(folder/"reference-vectors-256.npz",allow_pickle=False)
session=ort.InferenceSession(str(folder/"policy.onnx"),providers=["CPUExecutionProvider"])
prev=np.zeros(6,np.float32)
state=np.zeros(229,np.float32)
with subprocess.Popen([sys.argv[2]],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
    for i in range(256):
        obs=ref["obs"][i].copy()
        cmd=np.array([obs[6]/np.float32(2),obs[7]*np.float32(4)],dtype=np.float32)
        p.stdin.write(obs.tobytes()+cmd.tobytes())
        if i%3==0:
            # 遮挡期间也更新非零图，恢复时必须取最新缓存。
            image=ref["depth"][i if i!=159 else 160].copy()
            if 96<=i<159:
                image[:, :, 3:]=np.float32(i/256)
            p.stdin.write(image.tobytes())
        p.stdin.flush()
        x=np.frombuffer(p.stdout.read((25+1296+229)*4),dtype=np.float32)
        obs[19:]=prev
        assert np.array_equal(x[:25],obs),i
        assert np.array_equal(x[25:-229],ref["depth"][i].ravel()),i
        assert np.array_equal(x[-229:],state),i
        act,h=session.run(["action","h_out"],{"obs":x[:25].reshape(1,25),
            "depth":x[25:-229].reshape(1,1,27,48),"h_in":x[-229:].reshape(1,1,229)})
        assert np.isfinite(act).all() and np.isfinite(h).all()
        fifo=np.tile(obs,4) if not i else np.r_[state[153:228],obs]
        assert np.array_equal(h.ravel()[128:228],fifo)
        state=h.ravel()
        p.stdin.write(act.tobytes()+h.tobytes())
        p.stdin.flush()
        prev=np.frombuffer(p.stdout.read(24),np.float32)
        assert np.array_equal(prev,act.ravel().clip(-100,100))
    assert p.wait(timeout=5)==0
print("PASS 256 live-route inputs, masks (96..159), previous actions, GRU/FIFO state, outputs; simulated clock")
