"""Fake-model tests for experimental CPU multi-worker scheduling only."""

from concurrent.futures import ThreadPoolExecutor
import sys
from types import ModuleType,SimpleNamespace
import time
import unittest
from unittest.mock import patch

from cpu_thread_experiment import CASES,execute_cpu


class FakeWorker:
    def __init__(self,index):
        self.index=index; self.native_tid=None
        self.pool=ThreadPoolExecutor(max_workers=1)

    def work(self,model,state,budget,start):
        begin=time.perf_counter()-start
        phase=state["phase"]
        end=min(state["offset"]+budget,len(state["prompt"])) if phase=="prefill" else state["offset"]
        inputs=state["prompt"][state["offset"]:end] if phase=="prefill" else [state["tokens"][-1]]
        state["cache"].extend(inputs)
        token=sum(state["cache"])%17+1 if phase=="decode" or end==len(state["prompt"]) else None
        time.sleep(.001)
        return {"request":state["id"],"phase":phase,"input_tokens":len(inputs),
                "budget":budget if phase=="prefill" else None,"offset_after":end,
                "token":token,"worker":self.index,"started_s":begin,"ended_s":time.perf_counter()-start}


class Tests(unittest.TestCase):
    def test_all_modes_and_cache_ownership(self):
        module=ModuleType("mlx_lm.models.cache")
        module.make_prompt_cache=lambda model:[]
        inputs=[[1]*n for n in (16,4,12,5,8)]
        workers=[FakeWorker(0),FakeWorker(1)]
        reference=None
        try:
            with patch.dict(sys.modules,{"mlx_lm.models.cache":module}):
                for name,(policy,rounds,target) in CASES.items():
                    for count in (1,2):
                        run=execute_cpu(None,SimpleNamespace(eos_token_ids=set()),inputs,workers[:count],
                                        policy,rounds,target,SimpleNamespace(snapshot=lambda:{}),
                                        {"prefill_s_per_token":.01,"decode_step_s":.01})
                        tokens=[r["generated_tokens"] for r in run["requests"]]
                        if reference is None:
                            reference=tokens
                        self.assertEqual(tokens,reference,(name,count))
                        for row in run["requests"]:
                            units=sorted((s for s in run["trace"] if s["request"]==row["id"]),key=lambda s:s["started_s"])
                            self.assertTrue(all(a["ended_s"]<=b["started_s"] for a,b in zip(units,units[1:])))
                            if policy in ("fcfs","sjf","hrrn"):
                                self.assertEqual(len({s["worker"] for s in units}),1)
                        if count==1:
                            self.assertEqual(run["cross_phase_job_overlap_s"],0)
        finally:
            for worker in workers:
                worker.pool.shutdown()


if __name__=="__main__":
    unittest.main()
