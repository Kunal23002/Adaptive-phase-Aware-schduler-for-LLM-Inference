"""Timing-feedback heuristic. Targets are soft; all estimates use past work."""

from dataclasses import dataclass


@dataclass
class FeedbackBudget:
    target_gap_s: float = 0.5
    prefill_s_per_token: float = 0.0035
    decode_step_s: float = 0.05
    alpha: float = 0.25
    safety: float = 1.2
    chunks = (32, 64, 128, 256, 512)

    def __post_init__(self):
        if self.target_gap_s <= 0:
            raise ValueError("target_gap_s must be positive")

    def choose(self, now, last_tokens):
        age = max((now - t for t in last_tokens), default=0.0)
        # Conservative reserve for a whole serial decoder round, not just one
        # token operation. Includes accumulated age of the oldest decoder.
        reserve = self.safety * len(last_tokens) * self.decode_step_s
        room = self.target_gap_s - age - reserve
        fitting = [c for c in self.chunks if self.safety * c * self.prefill_s_per_token <= room]
        # No active output yet: discover waiting short prompts with modest
        # chunks rather than spending an initial long 512-token turn.
        budget = max(fitting) if fitting else self.chunks[0]
        if not last_tokens:
            budget = 128
        return budget, {"at_s": now, "decoder_count": len(last_tokens),
                        "oldest_age_s": age, "decode_reserve_s": reserve,
                        "headroom_s": room, "estimated_prefill_s_per_token": self.prefill_s_per_token,
                        "estimated_decode_step_s": self.decode_step_s,
                        "target_gap_s": self.target_gap_s,
                        "predicted_bound_s": age + reserve + self.safety * budget * self.prefill_s_per_token,
                        "fits_target": bool(fitting) if last_tokens else None}

    def observe(self, phase, input_tokens, duration):
        if phase == "prefill":
            observed = duration / input_tokens
            self.prefill_s_per_token = (1 - self.alpha) * self.prefill_s_per_token + self.alpha * observed
        else:
            self.decode_step_s = (1 - self.alpha) * self.decode_step_s + self.alpha * duration
