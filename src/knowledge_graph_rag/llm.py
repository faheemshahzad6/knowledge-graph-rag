"""The one open language model used for extraction, question parsing and answering (greedy decoding)."""

import time

MODEL_ID = "mlx-community/Qwen3-8B-4bit"
MODEL_REVISION = "545dc4251c05440727734bcd94334791f6ab0192"


class LLM:
    def __init__(self, model_id: str = MODEL_ID, revision: str = MODEL_REVISION):
        from mlx_lm import load

        self.model_id = model_id
        self.model, self.tokenizer = load(model_id, revision=revision)
        self.seconds = 0.0
        self.calls = 0

    def _prompt(self, system: str, user: str) -> list[int]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        # Qwen3's thinking mode is switched off: answers stay short and timings comparable.
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, tokenize=True)

    def batch(self, system: str, users: list[str], max_tokens: int = 256, batch_size: int = 8) -> list[str]:
        from mlx_lm import batch_generate

        out: list[str] = []
        t0 = time.perf_counter()
        for i in range(0, len(users), batch_size):
            prompts = [self._prompt(system, u) for u in users[i:i + batch_size]]
            res = batch_generate(self.model, self.tokenizer, prompts, max_tokens=max_tokens)
            out.extend(t.strip() for t in res.texts)
            print(f"  llm {len(out)}/{len(users)} {time.perf_counter() - t0:.0f} s", flush=True)
        self.seconds += time.perf_counter() - t0
        self.calls += len(users)
        return out
