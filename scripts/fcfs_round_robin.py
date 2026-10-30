"""Compare nonpreemptive FCFS and cooperative Round Robin on one model executor."""

from collections import deque
from datetime import datetime, timezone
from importlib.metadata import version
import json
import statistics
import time

from baseline_requests import ROOT


def execute(model, tokenizer, prompts, policy, chunk=128, limit=32, decode_rounds=1,
            target_gap_s=0.5, available_timing=False):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    states = [{"id": f"R{i+1}", "prompt_tokens": tokens,
               "offset": 0, "cache": make_prompt_cache(model), "tokens": [],
               "events": [], "phase": "prefill"} for i, tokens in enumerate(prompts)]
    queue = deque(range(len(states)))
    if policy == "sjf":
        queue = deque(sorted(queue, key=lambda i: (len(prompts[i]), i)))
    phase_policies = ("prefill_priority", "decode_priority", "balanced_phases")
    round_policies = ("fixed_rounds", "adaptive_rounds", "feedback_rounds")
    if decode_rounds < 1:
        raise ValueError("decode_rounds must be positive")
    if policy not in ("fcfs", "round_robin", "sjf", "hrrn") + phase_policies + round_policies:
        raise ValueError(f"Unknown policy: {policy}")
    # Equal output caps: common decode allowance plus prompt length is a proxy
    # for service, NOT an oracle for actual output length or measured future time.
    estimates = [len(p) + limit for p in prompts]
    select_hrrn = policy == "hrrn"
    next_phase = "prefill"
    trace = []
    pending_decode = deque()
    from feedback_budget import FeedbackBudget
    feedback = FeedbackBudget(target_gap_s) if policy == "feedback_rounds" else None
    mx.synchronize()
    start = time.perf_counter()
    while queue:
        ready = {p: [states[i]["id"] for i in queue if states[i]["phase"] == p]
                 for p in ("prefill", "decode")}
        budget = chunk
        decision = None
        if policy in round_policies:
            # One prefill chunk, then a snapshot of every ready decoder for
            # each configured round. The final prefill's new decoder joins too.
            if pending_decode:
                selected = pending_decode.popleft()
            elif ready["prefill"]:
                selected = next(i for i in queue if states[i]["phase"] == "prefill")
                if policy == "adaptive_rounds":
                    n = len(ready["decode"])
                    budget = 512 if n == 0 else 256 if n <= 2 else 128
                elif feedback:
                    budget, decision = feedback.choose(
                        time.perf_counter() - start,
                        [states[i]["events"][-1] for i in queue if states[i]["phase"] == "decode"])
            else:
                decoders = [i for i in queue if states[i]["phase"] == "decode"]
                pending_decode.extend(decoders * decode_rounds)
                selected = pending_decode.popleft()
            queue.remove(selected)
            queue.appendleft(selected)
        if policy in phase_policies:
            preferred = ("prefill" if policy == "prefill_priority" else
                         "decode" if policy == "decode_priority" else next_phase)
            selected_phase = preferred if ready[preferred] else (
                "decode" if preferred == "prefill" else "prefill")
            selected = next(i for i in queue if states[i]["phase"] == selected_phase)
            queue.remove(selected)
            queue.appendleft(selected)
            next_phase = "decode" if selected_phase == "prefill" else "prefill"
        if select_hrrn:
            waiting = 0.0 if not trace else time.perf_counter() - start
            index = max(queue, key=lambda i: (1.0 + waiting / estimates[i], -i))
            queue.remove(index)
            queue.appendleft(index)
            select_hrrn = False
        index = queue[0]
        state = states[index]
        phase = state["phase"]
        begin = time.perf_counter() - start
        if phase == "prefill":
            end = min(state["offset"] + budget, len(state["prompt_tokens"]))
            inputs = state["prompt_tokens"][state["offset"]:end]
            logits = model(mx.array([inputs]), cache=state["cache"])
            state["offset"] = end
            if end == len(state["prompt_tokens"]):
                token = int(mx.argmax(logits[0, -1, :]).item())
                state["tokens"].append(token)
                state["events"].append(time.perf_counter() - start)
                state["phase"] = "decode"
            else:
                mx.eval([c.state for c in state["cache"]])
        else:
            logits = model(mx.array([[state["tokens"][-1]]]), cache=state["cache"])
            token = int(mx.argmax(logits[0, -1, :]).item())
            state["tokens"].append(token)
            state["events"].append(time.perf_counter() - start)
        mx.synchronize()
        ended = time.perf_counter() - start
        if available_timing and (phase == "decode" or state["offset"] == len(state["prompt_tokens"])):
            # Matched engine comparison observes completed public work units,
            # rather than the slightly earlier argmax materialization time.
            state["events"][-1] = ended
        if feedback:
            feedback.observe(phase, len(inputs) if phase == "prefill" else 1, ended - begin)
        trace.append({"request": state["id"], "phase": phase,
                      "ready_prefill": ready["prefill"], "ready_decode": ready["decode"],
                      "prefill_budget": budget if phase == "prefill" else None,
                      "feedback": decision,
                      "input_tokens": len(inputs) if phase == "prefill" else 1,
                      "started_s": begin, "ended_s": ended})
        finished = bool(state["tokens"]) and (
            state["tokens"][-1] in tokenizer.eos_token_ids or len(state["tokens"]) >= limit)
        if finished:
            state["completed_s"] = time.perf_counter() - start
            state["finish_reason"] = "stop" if state["tokens"][-1] in tokenizer.eos_token_ids else "length"
            state["cache"] = None
            queue.popleft()
            pending_decode = deque(i for i in pending_decode if i != index)
            select_hrrn = policy == "hrrn"
        elif policy == "round_robin" or policy in phase_policies + round_policies:
            queue.rotate(-1)
        if policy in round_policies and phase == "prefill":
            decoders = [i for i in queue if states[i]["phase"] == "decode"]
            pending_decode.extend(decoders * decode_rounds)
    makespan = time.perf_counter() - start
    rows = []
    for state in states:
        events = state["events"]
        rows.append({"id": state["id"], "arrival_s": 0.0,
                     "prompt_tokens": len(state["prompt_tokens"]),
                     "first_token_s": events[0], "completed_s": state["completed_s"],
                     "max_token_gap_s": max((b-a for a,b in zip(events,events[1:])), default=0),
                     "token_times_s": events, "generated_tokens": state["tokens"],
                     "finish_reason": state["finish_reason"],
                     "text": tokenizer.decode(state["tokens"])})
    return {"policy": policy, "requests": rows, "trace": trace, "makespan_s": makespan,
            "mean_first_token_s": statistics.mean(r["first_token_s"] for r in rows),
            "mean_request_latency_s": statistics.mean(r["completed_s"] for r in rows),
            "output_tokens_s": sum(len(r["generated_tokens"]) for r in rows)/makespan}


def main():
    import mlx.core as mx
    from mlx_lm import load

    folder = ROOT / "results" / ("fcfs-rr-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load(str(ROOT / "models/Llama-3.2-3B-Instruct-4bit"))
    prompts = [
        "Amber: Reference material: " + "oak birch cedar maple pine. "*120 + "\nWrite a detailed numbered list of 100 uses for trees.",
        "Birch: Write a detailed numbered list of 100 uses for a notebook.",
        "Cypress: Reference material: " + "blue red green yellow. "*70 + "\nWrite a detailed numbered list of 100 uses for colors.",
        "Dahlia: Write a detailed numbered list of 100 uses for cardboard boxes.",
        "Elm: Reference material: " + "stone wood metal. "*50 + "\nWrite a detailed numbered list of 100 uses for building materials.",
    ]
    tokens = [tokenizer.encode(p) for p in prompts]
    report = {"versions": {k:version(k) for k in ("mlx-lm","mlx")},
              "model_revision": json.loads((ROOT/"configs/baseline.json").read_text())["model_revision"],
              "prompts": prompts, "prompt_token_counts": [len(t) for t in tokens],
              "arrival": "All five ready at time zero; FCFS ties resolved R1..R5",
              "prefill_chunk": 128, "max_new_tokens": 32,
              "execution": "One shared model, independent caches, greedy sampling, synchronized work-unit boundaries; no cross-request batching or HTTP. First token sampled from final prefill logits. EOS respected.",
              "runs": []}
    # Small independent check of pause/resume correctness before timed trials.
    checks = [tokenizer.encode("Count from one to twenty:"), tokenizer.encode("List the months:")]
    reference = execute(model, tokenizer, checks, "fcfs", chunk=8, limit=8)
    interleaved = execute(model, tokenizer, checks, "round_robin", chunk=8, limit=8)
    report["pause_resume_check"] = all(a["generated_tokens"] == b["generated_tokens"]
                                     for a,b in zip(reference["requests"],interleaved["requests"]))
    if not report["pause_resume_check"]:
        raise RuntimeError("Pause/resume token comparison failed")
    for trial in range(1,4):
        policies = ("fcfs","round_robin") if trial%2 else ("round_robin","fcfs")
        for policy in policies:
            execute(model,tokenizer,[tokenizer.encode("Say hello.")],"fcfs",limit=4)
            mx.clear_cache()
            result = execute(model,tokenizer,tokens,policy)
            result["trial"] = trial
            report["runs"].append(result)
            (folder/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
            print(json.dumps({k:v for k,v in result.items() if k not in ("requests","trace")}),flush=True)
    for policy in ("fcfs","round_robin"):
        runs = [r for r in report["runs"] if r["policy"]==policy]
        print(policy, json.dumps({key:statistics.mean(r[key] for r in runs)
              for key in ("mean_first_token_s","mean_request_latency_s","makespan_s","output_tokens_s")}))
    print("RESULTS",folder,flush=True)


if __name__ == "__main__":
    main()
