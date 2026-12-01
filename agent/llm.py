"""Calls the local SLM through its OpenAI-compatible endpoint (settings in config.yaml)."""
import time
from pathlib import Path

import yaml
from openai import OpenAI

CONFIG = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml").read_text())
client = OpenAI(base_url=CONFIG["model"]["base_url"], api_key="ollama")  # Ollama ignores the key


def chat(messages, model=None, think=False):
    """Send a conversation to the model. Returns (answer text, seconds taken)."""
    extra = {} if think else {"reasoning_effort": "none"}
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model or CONFIG["model"]["name"], messages=messages, **extra
    )
    return response.choices[0].message.content, time.perf_counter() - start


if __name__ == "__main__":
    text, seconds = chat([{"role": "user", "content": "Give me a 3-ingredient pasta recipe as JSON."}])
    print(text)
    print(f"{seconds:.1f} s")
