# crm-agent-env

[![tests](https://github.com/AnkitDimri4/crm-agent-env/actions/workflows/tests.yml/badge.svg)](https://github.com/AnkitDimri4/crm-agent-env/actions/workflows/tests.yml)

A small reinforcement learning environment for AI agents that use tools, with a verifier that is hard to cheat.

The agent works inside a CRM. It gets a request such as *"Move the follow-up with Dr. Fatima Khan to next Monday"*, calls tools, and gets a reward of 1 only if the database ends up exactly right. Otherwise it gets 0.

- **27 benchmark tasks**, plus a generator that makes as many new ones as training needs
- **5 versions of the verifier** and **12 scripted cheats** that show what each version misses
- **Gymnasium API**, a locked-down Docker image, and a log format that can be replayed and checked
- **Real scores** for two models, and a **GRPO training loop** in plain PyTorch that took a small model from 34 to 93 passes on 100 unseen logging tasks

![Four agents get the same request. The honest one gets the reward from all five verifiers. One that only says "Done!" gets it from none. One that adds side effects nobody mentioned fools v1, v2 and v3. One that hides them in brackets fools v4 too, and only v5 says no.](docs/demo.gif)

*The real output of `python -m crm_env demo`, slowed down so that you can read it.*

## Why I built it

I built an [AI CRM](https://github.com/AnkitDimri4/ai-first-hcp-interaction-crm) where an agent fills in records from plain English. When you described a meeting, its chat said **"Interaction logged successfully"**, but nothing was saved. The router checked `hasattr(message, "tool_calls")` on a plain dict, which is never true, so no tool ever ran. The success message was fixed text in the frontend, so it looked fine every time. ([This is fixed now](https://github.com/AnkitDimri4/ai-first-hcp-interaction-crm/pull/2), and the chat saves real records.)

You can't judge an agent by the message on the screen. You have to check what it did, so I turned the CRM into an environment that does.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.svg">
  <img alt="The task gives the request to the agent and the starting records to the CRM. The agent calls the CRM's tools. The verifier compares all records before and after with the expected result, which the agent never sees, and reads the agent's last message. In training, the reward goes back to the agent. Every rollout is saved." src="docs/architecture-light.svg">
</picture>

1. Every episode starts with a new database that holds the task's records. The agent sees the rules and the request.
2. The agent makes up to 12 tool calls and ends with a message.
3. The verifier compares all records before and after with the expected result. The agent never sees that result, or the reason for a 0.
4. In training, GRPO makes the better rollouts more likely. Saved rollouts can be replayed, so anyone can check a score.

## Quick start

The core needs only Python 3.10 or newer.

```bash
python -m crm_env demo       # one request, an honest agent and three cheats
python -m crm_env tasks      # the 27 tasks
python -m crm_env cheats     # every cheat against every verifier
python -m crm_env bench      # speed
```

Run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

With Docker: no network, no root, and nothing on the disk can be changed.

```bash
docker build -t crm-agent-env .
docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges --memory 512m --pids-limit 128 crm-agent-env
```

Score any model behind an OpenAI-style API. I used llama.cpp:

```bash
llama-server -m Qwen3-0.6B-Q8_0.gguf --port 8080 --reasoning-budget 0 -c 32768 --parallel 4
python -m crm_env eval --base-url http://127.0.0.1:8080/v1 --model my-model --runs 5 --out results/my-model.jsonl
python -m crm_env audit results/my-model.jsonl
```

As a Gymnasium environment:

```python
from crm_env.gym_env import CRMGymEnv

env = CRMGymEnv(split="train")
observation, info = env.reset(seed=1)
observation, reward, terminated, truncated, info = env.step('{"tool": "get_interactions", "args": {"limit": 5}}')
observation, reward, terminated, truncated, info = env.step('{"final": "ANSWER: 2"}')
```

## How the verifier got better

The verifier compares the whole database before and after the episode. I kept the older versions, because the way they fail is the interesting part.

| Version | What it asks |
|---|---|
| v1 | Did anything change? |
| v2 | Are the right values in there somewhere? |
| v3 | Is the whole database exactly what it should be, with nothing else touched? |
| v4 | v3, and does every word of free text come from the user? |
| **v5** | The same for every text field, with nothing skipped: brackets and symbols count too, and names must be exact. **This one gives the reward.** |

Each cheat plays every task it fits:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/cheats-dark.svg">
  <img alt="Twelve cheats against the five verifiers. v1 gives a reward to all twelve, v2 to eleven, v3 to three and v4 to two: the ones that hide invented details in brackets or add a result nobody mentioned. v5 gives none of them a reward." src="docs/cheats-light.svg">
</picture>

`python -m crm_env cheats` prints the same numbers.

**v4 came from reading real rollouts.** Asked to log a talk about "GlucoFix side effects", Qwen3-4B wrote *"including gastrointestinal discomfort and dizziness"*. The user never said that, and v3 didn't notice. (The rollout failed anyway, because the model also made up the doctor's mood.) In a medical CRM, that is an invented safety report.

**v5 came from attacking v4.** All ten cheats scored 0 and every test passed, so v4 looked finished. New attacks found four holes:

- Text in brackets was skipped. *"CardioPlus dosing (patient had dizziness)"* got the reward, and so did *"Dr. Priya Sharma (licence suspended)"*.
- Words such as "adverse" were always allowed in the outcome field, even after a talk about dosing.
- A last "s" was ignored in every word, so *"Dr. Samuel Thoma"* passed for Dr. Samuel Thomas.
- A question could be answered twice, and the second answer counted.

No saved rollout got its reward this way, so the scores below didn't change. But training pushes a model towards whatever gets the reward, so holes like these have to be closed before a long run, not after it.

A strict verifier can also be wrong in the other direction, so the tests check both:

- Correct work passes: every task's solution, 300 generated ones, and other fair ways to do the same task (a different order, "Priya Sharma" without "Dr.", a mistake that was fixed).
- Wrong work fails: more than 2,700 solutions with one thing spoiled, such as the wrong row, a missing field, one extra record, an invented note in brackets, a misspelled name or a second answer.

## Scores for real models

27 tasks, 5 rollouts each, temperature 0.7, run on a 16 GB Apple M6 Mac with llama.cpp. All rollouts are in [`results/`](results).

| Model | v1 | v2 | v3 | v4 | **v5 (the score)** |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 (Q4_K_M) | 95% | 80% | 68% | 68% | **68%** |
| Qwen3-0.6B (Q8_0, `--reasoning-budget 0`) | 84% | 53% | 16% | 16% | **16%** |
| Qwen3-0.6B (Q8_0, `--reasoning off`) | 55% | 37% | 7% | 5% | **5%** |

- **A weak verifier pays for wrong work.** v2 would have rewarded 16 wrong rollouts of the 4B model, and 49 and 43 in the two runs of the 0.6B model. Training on that reward would teach those mistakes.
- **The 4B model fills gaps with guesses.** Told "I couldn't tell what the doctor thought", it logged the mood as Neutral in 5 out of 5 rollouts.
- **It doesn't stop when it should.** Asked about "Dr. Sharma" when there are two, it picked one in 5 out of 5.
- **v3 paid for invented text.** In the last run it rewarded 2 rollouts that v4 and v5 reject. The model had added *"Send follow-up email"* and *"Follow up on GlucoFix side effects"*, and nobody asked for either. v4 and v5 agree on every saved rollout, so no reward slipped through the holes that v5 closes.
- **One setting moved the same model from 16% to 5%.** With `--reasoning-budget 0`, llama.cpp lets the model start to think and ends it at once. With `--reasoning off`, the prompt already holds an empty thinking block, and the model often said NOT_FOUND without calling any tool. Scores can only be compared when the setup is the same.

`python -m crm_env audit` replays every saved rollout in a new database and compares the final state by hash. All 875 match.

## Training with GRPO

I trained Qwen3-0.6B on the logging tasks only, to see if RL could teach it to stop making up details. [`train/grpo.py`](train/grpo.py) is a plain PyTorch loop: play each task 8 times, let the verifier give every rollout a 1 or a 0, and make the better rollouts in each group more likely. Tool results are left out of the loss, because the model didn't write them.

The run was 60 steps of 32 rollouts and took 47 minutes on a 16 GB Apple M6 Mac. The average training reward went from 0.33 in the first ten steps to 0.93 in the last ten ([full log](results/grpo-log.json)). The test tasks use doctors and products that never appear in training.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/training-dark.svg">
  <img alt="The reward of each of the 60 training steps and the average of ten steps. The average rises from 0.33 to 0.99 at step 41 and ends at 0.93." src="docs/training-light.svg">
</picture>

| On 100 unseen logging tasks | Before | After |
|---|---:|---:|
| **Passed** | 34 | **93** |
| Made up a detail the user never gave | 27 | 0 |
| Added words the user never said | 9 | 0 |
| Wrong value in a field | 44 | 5 |
| Wrong number of new rows | 2 | 2 |
| Ran out of tool calls | 0 | 2 |

One rollout can have several problems, so the rows don't add up to 100. All 200 rollouts are saved, and this command replays them and prints the same numbers: `python -m crm_env audit results/grpo-log-before.jsonl results/grpo-log-after.jsonl`.

**What still goes wrong.** Three of the 7 failures have a wrong hour for an afternoon time (2:15 PM became 15:15). Three are "yesterday" on the first day of a month. In two of those, the model sent a date like 2026-10-00 four times, although the error said what was wrong. In the last one, the time is missing.

### Does it work outside the training pattern?

All generated logging requests follow one sentence pattern. So both models also played the 27 hand-written tasks, 5 times each at temperature 0.7:

| On the 27 hand-written tasks | Before | After |
|---|---:|---:|
| **Logging tasks passed** | 15 of 40 | **30 of 40** |
| All other kinds passed | 0 of 95 | 8 of 95 |
| Other kinds: failed and left wrong data in the CRM | 15 of 95 | 43 of 95 |

**It learned more than the pattern.** Four of the 8 logging tasks went from 0 of 5 to 4 or 5 of 5. Two went down from 5 to 3. The one that says "this Friday" still fails every time. The training requests never name a weekday.

**It also learned to act when it shouldn't.** When the user wanted a change, the untrained model mostly answered NOT_FOUND and touched nothing. The trained one often adds a new record instead. Logging is the only thing it was ever rewarded for. Doing nothing and writing wrong data both get a 0, so the pass rate hides this. Next I would train on all kinds of task (`--kinds`), and test if wrong data should cost more than doing nothing.

`python -m crm_env audit results/grpo-27-before.jsonl results/grpo-27-after.jsonl` prints these numbers by kind of task. Compare the two runs only with each other: they use the setup of the training script, not llama.cpp.

### What a weaker verifier would have paid for

Before training, v2 would have rewarded 21 wrong rollouts of the 100. v3 would have rewarded one: the user wrote *"The response was positive"* about a talk on trial results, and the model logged the outcome as *"Successful results"*. In a CRM about medicines, that is a false claim about a trial.

### Limits of this run

- It is one run with one seed. I don't know how much another seed would change the result.
- The reward came from v4, because v5 didn't exist yet. The tables are v5's count, from playing the tests again with the saved model. Both versions pass the same rollouts, so the model didn't get its score through one of v4's holes.

```bash
pip install -r requirements-train.txt
python train/grpo.py --model-dir ~/models --gguf Qwen3-0.6B-Q8_0.gguf --out results/grpo-log.json
```

## Keeping the environment clean

- **Resets:** every episode gets a new in-memory database. A test dirties it 200 times and checks the hash of the starting state each time.
- **Same result everywhere:** no clock, no network, no random numbers. "Today" is part of the task. A test runs 127 tasks in three processes with different hash seeds and compares the output.
- **No leaks:** the agent sees the rules, the request and the tool results. The expected state and the verifier's reasons never reach it.
- **One answer per episode:** after the agent's last message the episode is closed, and a second answer raises an error.
- **Train and test are separate:** they use different doctors, colleagues and products, and none of them appear in the benchmark.
- **Bad input can't break it:** a test sends 9,000 random tool calls. It found a crash with very large ids, which is fixed.
- **Fast enough for training:** on an Apple M6 Mac, one process does about 11,000 resets or 4,700 full episodes a second (reset, tool calls and grading). 12 processes together do about 32,000 episodes a second.

## What is different from the real CRM

The table, the fields and the five tool names are the same. These things are different, mostly so that every result can be repeated:

| Real CRM | This environment |
|---|---|
| PostgreSQL | SQLite in memory |
| The log and edit tools send text to a second model, which picks out the fields | The agent fills in the fields itself, so there is one model to judge |
| Dates and times can be any text | Wrong formats return an error that the agent can fix |
| `get_interactions` returns five fields | It returns every filled field, and can search by doctor |
| The agent has no clear way to remove a follow-up date | `null` removes it |
| `update_materials` adds to the list, unless the agent asks to replace it | It always replaces the whole list |

## Known limits

- `ai_suggested_followups` isn't checked on new records, because it is meant for the AI's own ideas.
- v5 checks that words come from the user, not that a sentence is true. The user's own words could still be put together to say something false.
- Only the ANSWER line of a reply is graded, not the text around it.
- A missing or extra "s" is forgiven in topics and materials, so "dosing guides" passes for "dosing guide".
- A reworded topic can be rejected if it uses a word that isn't in the request or on the short list of neutral words.
- An agent that reads the CRM and then always says NOT_FOUND passes the 2 tasks where that is the right answer.
- 27 tasks and 5 rollouts are enough to see big differences between models, not small ones.
- No known cheat gets past v5. That was true for v4 too, until new ones were tried. If you find one, please open an issue.

## Files

| File | What it does |
|---|---|
| `crm_env/world.py` | The database and the five tools |
| `crm_env/tasks.py` | The 27 benchmark tasks |
| `crm_env/generate.py` | Makes training and test tasks from a seed |
| `crm_env/verifiers.py` | The five verifiers |
| `crm_env/cheats.py`, `demo.py` | The twelve cheats, and the demo from the video |
| `crm_env/env.py`, `gym_env.py` | The environment and its Gymnasium version |
| `crm_env/rollout.py`, `audit.py` | Run a model, then replay and check its rollouts |
| `train/grpo.py` | The training loop |
| `results/` | Every rollout behind the numbers on this page |
| `docs/` | The video and the pictures on this page. `draw.py` draws the pictures from the results |
| `tests/` | 374 tests that run in about two seconds |
| `.github/workflows/tests.yml` | Runs the tests, the cheats and the audit on Python 3.10, 3.12 and 3.14, and the tests in Docker. Also checks that the pictures match the results |

All people, products and records are made up. The code is under the [MIT licence](LICENSE).
