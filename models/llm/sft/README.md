---
base_model: openai-community/gpt2
library_name: peft
pipeline_tag: text-generation
license: mit
---

# GPT-2 classroom SFT adapter

This LoRA adapter must be loaded with GPT-2 revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`. It is not a standalone language model.
The SFT stage uses a 512-example Nectar QA subset for three epochs.
The RL stage starts from the SFT adapter and uses reward-weighted policy gradients
for a single-line answer of at least four words ending with a period.
See the repository README for all training commands, hyperparameters and licenses.

These models are small classroom demonstrations. Output can be repetitive,
incomplete or factually incorrect. The format reward does not score answer quality.
No production or safety performance is claimed. Training/evaluation data is English.
See `training_metrics.json` for actual results and the RL model's before/after outputs.
