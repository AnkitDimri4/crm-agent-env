"""Let a real model work on tasks, through any server that speaks the OpenAI chat API
(llama.cpp, vLLM, Groq, ...), and save every rollout so it can be checked later."""

import json
import os
import re
import time
import urllib.error
import urllib.request

from .env import CRMEnv


class ChatModel:
    def __init__(self, base_url, model, key_env="OPENAI_API_KEY", temperature=0.7, max_tokens=1024):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.settings = {"model": model, "temperature": temperature, "max_tokens": max_tokens}
        self.headers = {"Content-Type": "application/json", "User-Agent": "crm-agent-env"}
        if os.getenv(key_env):
            self.headers["Authorization"] = f"Bearer {os.environ[key_env]}"

    def reply(self, messages, tools, seed):
        body = json.dumps({**self.settings, "messages": messages, "tools": tools, "seed": seed}).encode()
        for wait in (2, 8, 30, None):
            try:
                request = urllib.request.Request(self.url, body, self.headers)
                with urllib.request.urlopen(request, timeout=300) as response:
                    return json.load(response)["choices"][0]["message"]
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503) or wait is None:
                    raise RuntimeError(f"The model server said {error.code}: {error.read().decode()[:300]}") from None
                time.sleep(wait)


def rollout(model, task, seed=0):
    """One full episode. Returns a plain dict that can be saved as a line of JSON."""
    env, started = CRMEnv(), time.time()
    messages = env.reset(task)
    while True:
        message = model.reply(messages, env.tools, seed)
        tool_calls = message.get("tool_calls") or []
        messages.append({"role": "assistant", "content": message.get("content") or "", **({"tool_calls": tool_calls} if tool_calls else {})})
        if not tool_calls:
            break
        for call in tool_calls:
            args = _arguments(call["function"].get("arguments"))
            if isinstance(args, str):  # broken JSON: servers refuse it in the history, so send {} back
                call["function"]["arguments"] = "{}"
            result = env.call_tool(call["function"]["name"], args)
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": json.dumps(result)})
            if env.over:
                break
        if env.over:
            break
    final = re.sub(r"<think>.*?(</think>|$)", "", message.get("content") or "", flags=re.DOTALL).strip()
    grade = env.finish(final)
    return {**to_record(env, grade, final, seed), "seconds": round(time.time() - started, 2)}


def to_record(env, grade, final, seed=0):
    """A finished episode as a plain dict. Saved as one line of JSON, it can be replayed by audit.py."""
    return {
        "task": env.task.id, "kind": env.task.kind, "seed": seed, "prompt": env.task.prompt,
        "calls": [{"tool": t, "args": a, "result": r} for t, a, r in env.calls], "final": final,
        "out_of_calls": env.out_of_calls, "by_verifier": grade.by_verifier, "problems": grade.problems,
        "state": grade.state,
    }


def _arguments(raw):
    """Models send arguments as JSON text. If it's broken, pass it on so the CRM answers with an error."""
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw or "{}")
    except ValueError:
        return raw
