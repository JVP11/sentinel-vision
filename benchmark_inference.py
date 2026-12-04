"""Benchmark an authorized local ONNX model; no downloads or camera input."""
import argparse
import json
import platform
import time
import numpy as np
import onnxruntime as ort

PROVIDERS={"cpu":"CPUExecutionProvider","cuda":"CUDAExecutionProvider","tensorrt":"TensorrtExecutionProvider"}

def benchmark(model, backend, shape, iterations=100, warmup=10):
    provider=PROVIDERS[backend]
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"{provider} unavailable; installed providers: {ort.get_available_providers()}")
    if iterations<1 or warmup<0 or any(x<=0 for x in shape):
        raise ValueError("Invalid benchmark parameters")
    options=ort.SessionOptions()
    options.enable_profiling=True
    session=ort.InferenceSession(model,sess_options=options,providers=[provider])
    inputs=session.get_inputs()
    if len(inputs)!=1 or inputs[0].type!="tensor(float)":
        raise ValueError("Expected one float32 model input")
    if provider not in session.get_providers():
        raise RuntimeError("Requested provider did not initialize")
    data={inputs[0].name:np.random.default_rng(42).random(shape,dtype=np.float32)}
    for _ in range(warmup):
        session.run(None,data)
    samples=[]
    for _ in range(iterations):
        start=time.perf_counter_ns()
        session.run(None,data)
        samples.append((time.perf_counter_ns()-start)/1e6)
    profile=session.end_profiling()
    with open(profile,encoding="utf-8") as handle:
        events=json.load(handle)
    actual=sorted({e.get("args",{}).get("provider") for e in events if e.get("args",{}).get("provider")})
    if provider not in actual:
        raise RuntimeError(f"No recorded execution on {provider}; observed {actual}")
    return {"requested_provider":provider,"observed_node_providers":actual,
        "onnxruntime":ort.__version__,"platform":platform.platform(),"shape":shape,
        "iterations":iterations,"warmup":warmup,"median_ms":float(np.median(samples)),
        "p95_ms":float(np.percentile(samples,95)),"profile":profile,
        "includes":"session.run with host inputs and outputs; synthetic inputs; no model accuracy claim"}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--backend",choices=PROVIDERS,default="cpu")
    p.add_argument("--shape",type=int,nargs="+",default=[1,3,224,224])
    p.add_argument("--iterations",type=int,default=100)
    p.add_argument("--warmup",type=int,default=10)
    a=p.parse_args()
    print(json.dumps(benchmark(a.model,a.backend,a.shape,a.iterations,a.warmup),indent=2))
