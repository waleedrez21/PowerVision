"""Predict the included test image using the final Qwen v3 prompt."""
from pathlib import Path

import ollama
from llm_harness_qwen import PROMPTS, predict


def main():
    sample = Path(__file__).with_name("test_sample.jpg")
    result = predict(ollama.chat, PROMPTS["v3"], sample)
    if result["prediction"] is None:
        raise SystemExit("Qwen returned an unparseable steering command")
    print(result["prediction"])


if __name__ == "__main__":
    main()
