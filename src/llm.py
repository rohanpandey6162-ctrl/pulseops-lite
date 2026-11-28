"""Thin Ollama client using the openai package. Settings come from .env."""
import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class LLM:
    def __init__(self, model=None, base_url=None, api_key=None,
                 temperature=0, seed=0, num_ctx=8192, timeout=300, max_connection_retries=2):
        self.model = model or os.getenv("LLM_MODEL", "qwen2.5:7b")
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
        self.temperature = temperature
        self.seed = seed
        self.num_ctx = num_ctx
        self.max_connection_retries = max_connection_retries
        self.client = OpenAI(base_url=self.base_url,
                             api_key=api_key or os.getenv("LLM_API_KEY", "ollama"),
                             timeout=timeout)

    def settings(self):
        """What goes into the trace so a run can be reproduced."""
        return {"model": self.model, "base_url": self.base_url, "temperature": self.temperature,
                "seed": self.seed, "num_ctx": self.num_ctx}

    def chat(self, messages, tools, json_mode=False):
        """One model call. Returns a plain dict:
        content, tool_calls [{id, name, arguments(str)}], prompt_tokens, completion_tokens, latency_s.
        """
        attempt = 0
        while True:
            start = time.perf_counter()
            try:
                extra = {"tools": tools} if tools else {}  # omit when there are no tools
                if json_mode:
                    extra["response_format"] = {"type": "json_object"}
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    seed=self.seed,
                    extra_body={"options": {"num_ctx": self.num_ctx}},
                    **extra,
                )
                break
            except (APIConnectionError, APITimeoutError):
                attempt += 1
                if attempt > self.max_connection_retries:
                    raise
                time.sleep(2)
        latency = time.perf_counter() - start

        message = response.choices[0].message
        tool_calls, seen_ids = [], set()
        for call in message.tool_calls or []:
            call_id = call.id
            if not call_id or call_id in seen_ids:  # model gave none (or a repeat): make one
                call_id = f"call_{uuid.uuid4().hex[:8]}"
            seen_ids.add(call_id)
            tool_calls.append({"id": call_id, "name": call.function.name,
                               "arguments": call.function.arguments})

        usage = response.usage
        return {
            "content": message.content or "",
            "tool_calls": tool_calls,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "latency_s": round(latency, 3),
        }
