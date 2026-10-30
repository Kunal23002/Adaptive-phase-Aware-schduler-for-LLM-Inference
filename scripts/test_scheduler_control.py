"""CPU-only control-flow tests with a fake model, not performance evidence."""

import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from fcfs_round_robin import execute


class Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class Logits:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, key):
        return Scalar(self.value)


def fake_model(inputs, cache):
    cache[0].state.extend(inputs[0])
    return Logits(sum(cache[0].state) % 17 + 1)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        core = ModuleType("mlx.core")
        core.array = lambda x: x
        core.argmax = lambda x: x
        core.eval = lambda x: None
        core.synchronize = lambda: None
        mlx = ModuleType("mlx")
        mlx.core = core
        cache = ModuleType("mlx_lm.models.cache")
        cache.make_prompt_cache = lambda model: [SimpleNamespace(state=[])]
        self.patcher = patch.dict(sys.modules, {"mlx": mlx, "mlx.core": core,
                                                "mlx_lm.models.cache": cache})
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.tokenizer = SimpleNamespace(eos_token_ids=set(), decode=lambda x: str(x))
        self.prompts = [[1] * n for n in (860, 17, 370, 18, 221)]

    def test_equivalence_and_all_adaptive_branches(self):
        reference = execute(fake_model, self.tokenizer, self.prompts, "fcfs")
        for policy in ("round_robin", "sjf", "hrrn", "prefill_priority", "decode_priority",
                       "balanced_phases", "fixed_rounds", "adaptive_rounds", "feedback_rounds"):
            for rounds in (1, 4):
                run = execute(fake_model, self.tokenizer, self.prompts, policy, decode_rounds=rounds)
                self.assertEqual([r["generated_tokens"] for r in reference["requests"]],
                                 [r["generated_tokens"] for r in run["requests"]])
                if policy == "adaptive_rounds":
                    self.assertEqual({s["prefill_budget"] for s in run["trace"] if s["phase"] == "prefill"},
                                     {128, 256, 512})

    def test_eos_removes_pending_round_entries(self):
        self.tokenizer.eos_token_ids = {1, 2, 3, 4, 5}
        for policy in ("adaptive_rounds", "fixed_rounds", "feedback_rounds"):
            reference = execute(fake_model, self.tokenizer, self.prompts, "fcfs")
            run = execute(fake_model, self.tokenizer, self.prompts, policy, decode_rounds=40)
            self.assertEqual([r["generated_tokens"] for r in reference["requests"]],
                             [r["generated_tokens"] for r in run["requests"]])

    def test_one_token_limit(self):
        run = execute(fake_model, self.tokenizer, self.prompts, "adaptive_rounds", limit=1, decode_rounds=4)
        self.assertTrue(all(len(r["generated_tokens"]) == 1 for r in run["requests"]))
        self.assertTrue(all(s["phase"] == "prefill" for s in run["trace"]))

    def test_reject_zero_rounds(self):
        with self.assertRaises(ValueError):
            execute(fake_model, self.tokenizer, self.prompts, "adaptive_rounds", decode_rounds=0)

    def test_feedback_budget_and_observation(self):
        from feedback_budget import FeedbackBudget
        controller = FeedbackBudget()
        self.assertEqual(controller.choose(0, [0])[0], 64)
        controller.observe("prefill", 100, 0.1)
        self.assertLess(controller.prefill_s_per_token, 0.0035)
        self.assertEqual(controller.choose(1, [0])[0], 32)
        self.assertFalse(controller.choose(1, [0])[1]["fits_target"])
        self.assertEqual(controller.choose(1, [])[0], 128)
        with self.assertRaises(ValueError):
            FeedbackBudget(0)

    def test_feedback_decode_count_and_slowdown(self):
        from feedback_budget import FeedbackBudget
        controller = FeedbackBudget(prefill_s_per_token=0.001)
        self.assertGreater(controller.choose(0, [0])[0], controller.choose(0, [0]*5)[0])
        before = controller.choose(0, [0])[0]
        controller.observe("prefill", 32, 2.0)
        self.assertLess(controller.choose(0, [0])[0], before)

    def test_available_timing_at_completed_unit(self):
        run=execute(fake_model,self.tokenizer,self.prompts,"feedback_rounds",available_timing=True)
        for row in run["requests"]:
            progress=0
            observed=[]
            for step in run["trace"]:
                if step["request"]!=row["id"]:
                    continue
                if step["phase"]=="prefill":
                    progress+=step["input_tokens"]
                if step["phase"]=="decode" or progress==row["prompt_tokens"]:
                    observed.append(step["ended_s"])
            self.assertEqual(observed,row["token_times_s"])


if __name__ == "__main__":
    unittest.main()
