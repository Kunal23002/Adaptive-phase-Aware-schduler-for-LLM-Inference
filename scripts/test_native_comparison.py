"""CPU-only tests for observation wrapper and matched metric definitions."""

import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from native_comparison import metrics, native_execute


class WrapperTests(unittest.TestCase):
    def test_batched_availability_and_explicit_drain(self):
        calls=[]
        core=ModuleType("mlx.core")
        core.synchronize=lambda stream:calls.append(("sync",stream))
        mlx=ModuleType("mlx")
        mlx.core=core
        generate=ModuleType("mlx_lm.generate")

        class FakeGenerator:
            def __init__(self,model,**kwargs):
                self.stream="native_stream"
                self.limit=kwargs["max_tokens"]
                self.step=0
                self.initial=True
                calls.append(("config",kwargs))

            def insert(self,inputs,max_tokens):
                self.ids=list(range(len(inputs)))
                return self.ids

            def next(self):
                if self.initial:
                    self.initial=False
                    return [object()],[]
                self.step+=1
                return [],[SimpleNamespace(uid=i,token=10+self.step,
                                           finish_reason="length" if self.step==self.limit else None)
                           for i in self.ids]

            def close(self):
                calls.append(("close",))

        generate.BatchGenerator=FakeGenerator
        tokenizer=SimpleNamespace(eos_token_ids={99},decode=str)
        with patch.dict(sys.modules,{"mlx":mlx,"mlx.core":core,"mlx_lm.generate":generate}):
            run=native_execute(None,tokenizer,[[1,2],[3]],chunk=128,limit=3)
        self.assertEqual(run["requests"][0]["token_times_s"],run["requests"][1]["token_times_s"])
        self.assertEqual(run["requests"][0]["generated_tokens"],[11,12,13])
        self.assertEqual(len(run["trace"]),4)
        self.assertEqual(sum(c[0]=="sync" for c in calls),2)
        self.assertEqual(calls[-1],("close",))
        metrics(run)

    def test_common_metric_formulas(self):
        run={"requests":[{"arrival_s":0,"token_times_s":[.1,.2,.4],"generated_tokens":[1,2,3]},
                         {"arrival_s":0,"token_times_s":[.3,.5,.8],"generated_tokens":[1,2,3]}]}
        metrics(run)
        self.assertAlmostEqual(run["metrics"]["ttft_s"],.2)
        self.assertAlmostEqual(run["metrics"]["output_completion_s"],.6)
        self.assertAlmostEqual(run["metrics"]["tpot_s"],.2)
        self.assertAlmostEqual(run["metrics"]["makespan_s"],.8)
        self.assertAlmostEqual(run["metrics"]["output_tokens_s"],7.5)


if __name__=="__main__":
    unittest.main()
