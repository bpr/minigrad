"""Runs GPT-2: tokenizes text, loads the published weights, and generates.

Load a model with `minigrad.llm.gpt2` to continue one prompt, or a batch of
prompts that start together. Use `minigrad.llm.batching` to serve requests
that arrive at any time. Both work on token ids, which `minigrad.llm.bpe`
converts from and to text.
"""
