"""Separate CPU-only screening harness; main GPU scheduler is unchanged."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from importlib.metadata import version
import csv
import json
import random
import statistics
import threading
import time

from baseline_requests import ROOT
from feedback_budget import FeedbackBudget
from native_comparison import metrics
from cpu_thread_sampling import ThreadCPU, CPUSampler


CASES={"fcfs":("fcfs",1,.5),"round_robin":("round_robin",1,.5),
       "sjf":("sjf",1,.5),"hrrn":("hrrn",1,.5),
       "prefill_priority":("prefill_priority",1,.5),"decode_priority":("decode_priority",1,.5),
       "balanced_phases":("balanced_phases",1,.5),"fixed_rounds":("fixed_rounds",1,.5),
       "count_adaptive":("adaptive_rounds",1,.5),"adaptive4":("adaptive_rounds",4,.5),
       "feedback500ms":("feedback_rounds",1,.5),"feedback1000ms":("feedback_rounds",1,1.)}
WORKLOAD=["Amber: List ten different animals, one per line.",
          "Birch: Count to ten.","Cypress: List five colors.",
          "Dahlia: List months.","Elm: Explain what a tree is in one sentence."]


class Worker:
    def __init__(self,index):
        self.index=index
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix=f"inference-cpu-{index}")
        self.pool.submit(self.initialize).result()
        self.native_tid=None

    def initialize(self):
        import mlx.core as mx
        self.stream=mx.new_stream(mx.cpu)
        self.python_tid=threading.get_native_id()

    def warm(self):
        import mlx.core as mx
        with mx.stream(self.stream):
            value=mx.add(mx.array([1,2]),mx.array([3,4]))
            mx.eval(value); mx.synchronize(self.stream)

    def work(self,model,state,budget,start):
        import mlx.core as mx
        phase=state["phase"]
        with mx.stream(self.stream):
            begin=time.perf_counter()-start
            if phase=="prefill":
                end=min(state["offset"]+budget,len(state["prompt"]))
                inputs=state["prompt"][state["offset"]:end]
            else:
                end=state["offset"]
                inputs=[state["tokens"][-1]]
            logits=model(mx.array([inputs]),cache=state["cache"])
            emits=phase=="decode" or end==len(state["prompt"])
            token=mx.argmax(logits[0,-1,:]) if emits else None
            # Fully materialize the private cache before any cross-stream handoff.
            mx.eval([c.state for c in state["cache"]],*([token] if emits else []))
            mx.synchronize(self.stream)
            token=int(token.item()) if emits else None
            return {"request":state["id"],"phase":phase,"input_tokens":len(inputs),
                    "budget":budget if phase=="prefill" else None,"offset_after":end,
                    "token":token,"worker":self.index,"python_tid":self.python_tid,
                    "stream_native_tid":self.native_tid,
                    "started_s":begin,"ended_s":time.perf_counter()-start}

    def close(self):
        self.pool.submit(self.warm).result()
        self.pool.shutdown(wait=True)


def execute_cpu(model,tokenizer,inputs,workers,policy,rounds,target,reader,priors,limit=4):
    from mlx_lm.models.cache import make_prompt_cache
    states=[{"id":f"R{i+1}","prompt":p,"offset":0,"cache":make_prompt_cache(model),
             "tokens":[],"events":[],"phase":"prefill","done":False} for i,p in enumerate(inputs)]
    ready=deque(range(len(states)))
    running={}; owners={}; trace=[]; dispatch=[]
    nonpreemptive=policy in ("fcfs","sjf","hrrn")
    round_policy=policy in ("fixed_rounds","adaptive_rounds","feedback_rounds")
    pending=deque(); cycle_open=False; cycle_id=0; next_phase="prefill"
    controller=FeedbackBudget(target,prefill_s_per_token=priors["prefill_s_per_token"],decode_step_s=priors["decode_step_s"])
    controller.chunks=(1,2,4,8)
    process_start=time.process_time(); start=time.perf_counter()
    sampler=CPUSampler(reader,[w.native_tid for w in workers],start); sampler.begin()

    def choose(worker):
        nonlocal cycle_open,cycle_id,next_phase
        decision=None; budget=4
        if nonpreemptive:
            unowned=[i for i in ready if i not in owners.values()]
            if worker.index in owners:
                index=owners[worker.index]
                if index not in ready:
                    return None
            elif not unowned:
                return None
            elif policy=="sjf":
                index=min(unowned,key=lambda i:(len(inputs[i])+limit,i))
            elif policy=="hrrn":
                elapsed=time.perf_counter()-start if trace else 0.
                index=max(unowned,key=lambda i:(1+elapsed/(len(inputs[i])+limit),-i))
            else:
                index=unowned[0]
            owners[worker.index]=index
        elif round_policy:
            if cycle_open and not pending and not running:
                cycle_open=False
            if not cycle_open:
                if not ready:
                    return None
                cycle_id+=1; cycle_open=True
                prefills=[i for i in ready if states[i]["phase"]=="prefill"]
                decoders=[i for i in ready if states[i]["phase"]=="decode"]
                if prefills:
                    # Prefill is dispatched first; decoder tasks may overlap it.
                    index=prefills[0]
                    pending.extend(decoders*rounds)
                else:
                    pending.extend(decoders*rounds)
                    index=pending.popleft()
            else:
                eligible=next((i for i in pending if i in ready),None)
                if eligible is None:
                    return None
                index=eligible; pending.remove(index)
            if states[index]["phase"]=="prefill":
                n=sum(s["phase"]=="decode" and not s["done"] for s in states)
                if policy=="adaptive_rounds":
                    budget=8 if n==0 else 4 if n<=2 else 2
                elif policy=="feedback_rounds":
                    active=[s["events"][-1] for s in states if s["phase"]=="decode" and not s["done"]]
                    if active:
                        budget,decision=controller.choose(time.perf_counter()-start,active)
                    else:
                        budget=4
        else:
            if not ready:
                return None
            preferred=("prefill" if policy=="prefill_priority" else "decode" if policy=="decode_priority" else next_phase)
            if policy=="round_robin":
                index=ready[0]
            else:
                index=next((i for i in ready if states[i]["phase"]==preferred),ready[0])
                next_phase="decode" if states[index]["phase"]=="prefill" else "prefill"
        ready.remove(index)
        return index,budget,decision

    try:
        while ready or running:
            busy={w.index for _,w in running.values()}
            for worker in workers:
                if worker.index in busy:
                    continue
                selected=choose(worker)
                if selected is None:
                    continue
                index,budget,decision=selected
                dispatch.append({"at_s":time.perf_counter()-start,"request":states[index]["id"],
                                 "worker":worker.index,"phase":states[index]["phase"],"budget":budget,
                                 "cycle":cycle_id if round_policy else None,"feedback":decision,
                                 "ready_after":[states[i]["id"] for i in ready]})
                future=worker.pool.submit(worker.work,model,states[index],budget,start)
                running[future]=(index,worker)
            if not running:
                raise RuntimeError("Scheduler stalled with unfinished requests")
            done,_=wait(running,return_when=FIRST_COMPLETED)
            for future in sorted(done,key=lambda f:f.result()["ended_s"]):
                index,worker=running.pop(future)
                unit=future.result(); state=states[index]
                trace.append(unit)
                controller.observe(unit["phase"],unit["input_tokens"],unit["ended_s"]-unit["started_s"])
                state["offset"]=unit["offset_after"]
                if unit["token"] is not None:
                    state["tokens"].append(unit["token"]); state["events"].append(unit["ended_s"])
                    state["phase"]="decode"
                finished=bool(state["tokens"]) and (len(state["tokens"])>=limit or state["tokens"][-1] in tokenizer.eos_token_ids)
                if finished:
                    state["done"]=True
                    state["finish_reason"]="stop" if state["tokens"][-1] in tokenizer.eos_token_ids else "length"
                    state["cache"]=None
                    owners.pop(worker.index,None)
                    pending=deque(i for i in pending if i!=index)
                else:
                    if nonpreemptive:
                        ready.appendleft(index)
                    else:
                        ready.append(index)
                    if round_policy and unit["phase"]=="prefill" and state["phase"]=="decode":
                        pending.extend([index]*rounds)
        wall=time.perf_counter()-start
        cpu=time.process_time()-process_start
    finally:
        sampling=sampler.finish()
    rows=[{"id":s["id"],"arrival_s":0.,"prompt_tokens":len(s["prompt"]),
           "generated_tokens":s["tokens"],"token_times_s":s["events"],
           "finish_reason":s["finish_reason"]} for s in states]
    run={"policy":policy,"worker_count":len(workers),"requests":rows,"trace":trace,
         "dispatch":dispatch,"wall_s":wall,"process_cpu_s":cpu,"cpu_per_wall":cpu/wall,
         "native_cpu_sampling":sampling}
    metrics(run)
    overlaps=[max(0,min(a["ended_s"],b["ended_s"])-max(a["started_s"],b["started_s"]))
              for i,a in enumerate(trace) for b in trace[i+1:] if a["worker"]!=b["worker"] and a["phase"]!=b["phase"]]
    run["cross_phase_job_overlap_s"]=sum(overlaps)
    return run


def main():
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    folder=ROOT/"results"/("cpu-threads-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True,exist_ok=False)
    mx.set_default_device(mx.cpu)
    model,tokenizer=load(str(ROOT/"models/Llama-3.2-3B-Instruct-4bit"))
    mx.eval(model.parameters())
    inputs=[tokenizer.encode(p) for p in WORKLOAD]
    # Private RoPE frequency arrays are not necessarily in parameters(). A full
    # main-thread warm-up materializes those graphs on their owning CPU stream.
    initial_cache=make_prompt_cache(model)
    initial_logits=model(mx.array([inputs[0][:4]]),cache=initial_cache)
    mx.eval(initial_logits,[c.state for c in initial_cache]); mx.synchronize()
    del initial_cache,initial_logits
    reader=ThreadCPU()
    workers=[Worker(i) for i in range(2)]
    try:
        for worker in workers:
            before=reader.snapshot()
            worker.pool.submit(worker.warm).result()
            after=reader.snapshot()
            created=set(after)-set(before)
            worker.native_tid=next(iter(created)) if len(created)==1 else None
        print("STREAM_THREAD_MAPPING",[(w.index,w.python_tid,w.native_tid) for w in workers],flush=True)
        # Common CPU calibration, outside timing, shared across all modes.
        cache=make_prompt_cache(model)
        seed={"id":"warm","phase":"prefill","prompt":inputs[0][:4],"offset":0,"cache":cache,"tokens":[]}
        p=workers[0].pool.submit(workers[0].work,model,seed,4,time.perf_counter()).result()
        seed.update(phase="decode",offset=4,tokens=[p["token"]])
        d=workers[0].pool.submit(workers[0].work,model,seed,4,time.perf_counter()).result()
        priors={"prefill_s_per_token":(p["ended_s"]-p["started_s"])/4,
                "decode_step_s":d["ended_s"]-d["started_s"]}
        report={"versions":{k:version(k) for k in ("mlx","mlx-lm")},"device":str(mx.default_device()),
                "model_revision":json.loads((ROOT/"configs/baseline.json").read_text())["model_revision"],
                "prompts":WORKLOAD,"prompt_token_counts":list(map(len,inputs)),"output_cap":4,
                "cases":CASES,"repeats":1,"cpu_calibration":priors,
                "settings":"Five short CPU-specific prompts, all ready at zero. Fixed chunk4, count budgets8/4/2, feedback chunks1/2/4/8; targets .5/1s unchanged. One screening pass per policy/worker-count; no statistical ranking.",
                "semantics":"Two general-purpose CPU workers with separate streams; no core pinning. FCFS/SJF/HRRN hold a worker for a whole request (multi-server variants). RR/phase policies dispatch one ready unit per free worker. Round policies may overlap the cycle's prefill with ready decoder work, then barrier before next prefill cycle. At most one in-flight job per request; fully materialized caches before handoff.",
                "runs":[]}
        order=[(name,count) for name in CASES for count in (1,2)]
        random.Random(259).shuffle(order)
        for name,count in order:
            policy,rounds,target=CASES[name]
            run=execute_cpu(model,tokenizer,inputs,workers[:count],policy,rounds,target,reader,priors)
            run.update(case=name,repeat=1)
            report["runs"].append(run)
            (folder/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
            print(json.dumps({"case":name,"workers":count,**run["metrics"],
                              "process_cpu_per_wall":run["cpu_per_wall"],"cross_phase_job_overlap_s":run["cross_phase_job_overlap_s"],
                              "parallel_native_cpu_intervals":run["native_cpu_sampling"]["parallel_cpu_intervals"]}),flush=True)
        ref=[r["generated_tokens"] for r in report["runs"][0]["requests"]]
        report["output_matches"]=[{"case":r["case"],"workers":r["worker_count"],
                                   "match":[row["generated_tokens"] for row in r["requests"]]==ref} for r in report["runs"]]
        (folder/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
        with (folder/"per_request_metrics.csv").open("w",newline="") as out:
            fields=["case","worker_count","id","ttft_s","output_completion_s","tpot_s","max_token_gap_s"]
            writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
            for run in report["runs"]:
                for row in run["requests"]:
                    writer.writerow({k:run[k] if k in ("case","worker_count") else row[k] for k in fields})
        print("RESULTS",folder,flush=True)
        print("ALL_OUTPUTS_MATCH",all(v["match"] for v in report["output_matches"]),flush=True)
    finally:
        for worker in workers:
            worker.close()


if __name__=="__main__":
    main()
