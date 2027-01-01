"""GRPO in plain PyTorch: train a small model on this environment, with full multi-turn episodes.

One step:
  1. Take a few training tasks and play each one several times (a group).
  2. The verifier gives every rollout 1 or 0.
  3. Advantage = how much better a rollout did than the rest of its group.
  4. Make the model's own tokens more likely in good rollouts and less likely in bad ones.

Tokens that came from the CRM (tool results) are masked out of the loss: the model didn't write them,
so it must not be trained to. Each batch is used for one update only, so the old and new policy are
the same when the loss is computed, and the clipping in the GRPO paper would do nothing. It's left
out, and so is the KL term.

    python train/grpo.py --model-dir ~/models --gguf Qwen3-0.6B-Q8_0.gguf --out results/grpo.json
"""

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crm_env.audit import name_problem  # noqa: E402
from crm_env.env import CRMEnv  # noqa: E402
from crm_env.generate import TEMPLATES, generate  # noqa: E402
from crm_env.rollout import to_record  # noqa: E402

NEXT_TURN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # Qwen3's prompt for a reply without thinking


@dataclass
class Rollout:
    task: object
    env: CRMEnv
    ids: list                                   # every token so far
    mine: list = field(default_factory=list)    # True for tokens the model wrote
    reward: float = 0.0
    problems: list = field(default_factory=list)
    record: dict = None                         # the finished episode, in the format that audit.py replays
    done: bool = False


class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        source = dict(gguf_file=args.gguf) if args.gguf else {}
        path = str(Path(args.model_dir).expanduser())
        self.tok = AutoTokenizer.from_pretrained(path, **source)
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>")
        if self.device == "mps":
            torch.mps.set_per_process_memory_fraction(0.6)  # leave room for everything else on the Mac
        model = load_model(path, source).to(self.device)
        lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
        self.model = get_peft_model(model, lora)
        # Recompute activations in the backward pass and don't store them: slower, but long episodes fit in memory.
        self.model.activation_checkpointing_enable()
        self.model.enable_input_require_grads()
        self.weights = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.weights, lr=args.lr, weight_decay=0.0)

    # ---------- playing ----------

    def play(self, tasks, temperature):
        rollouts = []
        for task in tasks:
            env = CRMEnv()
            text = self.tok.apply_chat_template(env.reset(task), tools=env.tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = self.tok(text, add_special_tokens=False).input_ids
            rollouts.append(Rollout(task, env, ids, [False] * len(ids)))
        for _ in range(self.args.max_turns):
            waiting = [r for r in rollouts if not r.done and len(r.ids) < self.args.max_length]
            for start in range(0, len(waiting), self.args.batch):
                part = waiting[start:start + self.args.batch]
                for rollout, new in zip(part, self.write([r.ids for r in part], temperature)):
                    self.take_turn(rollout, new)
                self.free_memory()
        for rollout in rollouts:
            if not rollout.done:  # it never gave a last message
                rollout.env.out_of_calls = True
                self.grade(rollout, "")
        return rollouts

    @torch.no_grad()
    def write(self, prompts, temperature):
        """The model's next message for each prompt, as token ids."""
        self.model.eval()
        width, pad = max(map(len, prompts)), self.tok.pad_token_id
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=self.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        how = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature else dict(do_sample=False)
        out = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=self.args.max_tokens,
                                  eos_token_id=self.end, pad_token_id=pad, **how)[:, width:].tolist()
        return [new[:new.index(self.end) + 1] if self.end in new else new for new in out]

    def take_turn(self, rollout, new):
        """Add the model's message, run its tool calls, and add the results for the next turn."""
        rollout.ids += new
        rollout.mine += [True] * len(new)
        text = self.tok.decode([t for t in new if t != self.end])
        calls = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
        if not calls:
            return self.grade(rollout, text.strip())
        results = []
        for call in calls:
            try:
                call = json.loads(call)
                name, args = call["name"], call.get("arguments", {})
            except (ValueError, KeyError, TypeError):
                name, args = "broken JSON", {}
            results.append(json.dumps(rollout.env.call_tool(name, args)))
            if rollout.env.over:
                return self.grade(rollout, "")
        answer = "\n".join(f"<tool_response>\n{r}\n</tool_response>" for r in results)
        ids = self.tok(f"\n<|im_start|>user\n{answer}<|im_end|>\n{NEXT_TURN}", add_special_tokens=False).input_ids
        rollout.ids += ids
        rollout.mine += [False] * len(ids)

    def grade(self, rollout, final):
        grade = rollout.env.finish(final)
        rollout.reward, rollout.problems, rollout.done = grade.reward, grade.problems, True
        rollout.record = to_record(rollout.env, grade, final)
        rollout.env.close()

    def free_memory(self):
        if self.device == "mps":
            torch.mps.empty_cache()

    # ---------- learning ----------

    def learn(self, groups):
        """One GRPO update. Groups where every rollout got the same reward teach nothing and are skipped."""
        batch = []
        for group in groups:
            rewards = torch.tensor([r.reward for r in group])
            if rewards.std() > 0:
                batch += zip(group, ((rewards - rewards.mean()) / rewards.std()).tolist())
        if not batch:
            return 0
        self.model.train()
        for rollout, advantage in batch:
            loss = -advantage * self.log_probs(rollout).mean() / len(batch)
            loss.backward()
            self.free_memory()
        torch.nn.utils.clip_grad_norm_(self.weights, 1.0)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return len(batch)

    def log_probs(self, rollout):
        """How likely the model finds each token that it wrote itself."""
        wrote = torch.tensor(rollout.mine, device=self.device).nonzero().squeeze(1)
        ids = torch.tensor([rollout.ids[:wrote[-1] + 1]], device=self.device)  # nothing after its last word matters
        inner = self.model.get_base_model()
        hidden = inner.model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state[0]
        logits = inner.lm_head(hidden[wrote - 1]).float()  # only where needed: the vocabulary is huge
        return torch.log_softmax(logits, -1).gather(1, ids[0, wrote].unsqueeze(1)).squeeze(1)


def load_model(path, source):
    if not source:
        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    # Unpack the 8-bit GGUF weights into a normal model that LoRA can train.
    packed = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, **source)
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path, **source), dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(packed.state_dict(), strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    model.tie_weights()
    return model


def score(trainer, kinds, count, path):
    """Passes on unseen test tasks (other doctors, other products), always taking the likeliest token.

    Every rollout is saved in `path`, so that audit.py can check the score later."""
    result, lines = {}, []
    for kind in kinds:
        rollouts = trainer.play([generate("test", seed, kind) for seed in range(count)], temperature=0)
        lines += [json.dumps(r.record) + "\n" for r in rollouts]
        # In how many rollouts did each problem happen?
        problems = Counter(p for r in rollouts for p in {name_problem(p) for p in r.problems})
        result[kind] = {"passed": int(sum(r.reward for r in rollouts)), "of": count, "problems": dict(problems.most_common())}
    path.write_text("".join(lines))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--gguf", help="file name, when the model is a GGUF file")
    parser.add_argument("--kinds", default="log", help=f"any of: {', '.join(TEMPLATES)}")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--groups", type=int, default=4, help="tasks per step")
    parser.add_argument("--group-size", type=int, default=8, help="rollouts per task")
    parser.add_argument("--batch", type=int, default=8, help="rollouts written at the same time")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=200, help="per turn")
    parser.add_argument("--max-length", type=int, default=3500, help="an episode longer than this many tokens ends without a reward")
    parser.add_argument("--test-tasks", type=int, default=100, help="test tasks per kind")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path, help="folder for the trained LoRA weights")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    kinds = args.kinds.split(",")
    trainer = Trainer(args)

    log = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ("model_dir", "out", "save")}, "steps": []}
    log["before"] = score(trainer, kinds, args.test_tasks, args.out.with_name(f"{args.out.stem}-before.jsonl"))
    print("before", log["before"], flush=True)
    for step in range(1, args.steps + 1):
        started = time.time()
        tasks = [generate("train", rng.randrange(10**9), kinds[(step + i) % len(kinds)]) for i in range(args.groups)]
        rollouts = trainer.play([t for t in tasks for _ in range(args.group_size)], temperature=1.0)
        groups = [rollouts[i:i + args.group_size] for i in range(0, len(rollouts), args.group_size)]
        used = trainer.learn(groups)
        log["steps"].append({"reward": [sum(r.reward for r in g) / len(g) for g in groups], "kinds": [t.id.split("-")[1] for t in tasks], "used": used, "seconds": round(time.time() - started, 1)})
        print(step, log["steps"][-1], flush=True)
        args.out.write_text(json.dumps(log, indent=1))
        if args.save and step % 10 == 0:
            trainer.model.save_pretrained(args.save)
    log["after"] = score(trainer, kinds, args.test_tasks, args.out.with_name(f"{args.out.stem}-after.jsonl"))
    print("after", log["after"], flush=True)
    args.out.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
