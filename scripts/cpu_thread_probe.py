"""Offline feasibility probe; not a full scheduling benchmark."""

from concurrent.futures import ThreadPoolExecutor
import json
import time

from baseline_requests import ROOT


def main():
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    mx.set_default_device(mx.cpu)
    model, tokenizer = load(str(ROOT/"models/Llama-3.2-3B-Instruct-4bit"))
    mx.eval(model.parameters())
    inputs=[tokenizer.encode("Count from one to twenty:"),tokenizer.encode("List the months:")]

    def work(tokens,cache):
        stream=mx.new_stream(mx.cpu)
        with mx.stream(stream):
            begin=time.perf_counter()
            logits=model(mx.array([tokens]),cache=cache)
            token=mx.argmax(logits[0,-1,:])
            mx.eval(token,[c.state for c in cache])
            mx.synchronize(stream)
            return {"token":int(token.item()),"seconds":time.perf_counter()-begin}

    ref=work(inputs[0],make_prompt_cache(model))
    print("CPU_PREFILL",json.dumps({"tokens":len(inputs[0]),**ref}),flush=True)
    a=make_prompt_cache(model)
    first=work(inputs[0],a)
    decode=work([first["token"]],a)
    print("CPU_DECODE",json.dumps(decode),flush=True)
    a=make_prompt_cache(model)
    first=work(inputs[0],a)
    begin=time.perf_counter()
    cpu=time.process_time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        p=pool.submit(work,inputs[1],make_prompt_cache(model))
        d=pool.submit(work,[first["token"]],a)
        results=[p.result(),d.result()]
    print("CPU_TWO_THREADS",json.dumps({"results":results,"wall_s":time.perf_counter()-begin,
                                        "process_cpu_s":time.process_time()-cpu,
                                        "decode_matches":results[1]["token"]==decode["token"]}),flush=True)


if __name__=="__main__":
    main()
