# sps_genai: word embeddings and CIFAR-10 classification

The CNN uses two convolutional layers, ReLU activations, max-pooling layers, and fully connected layers.
The classifier was trained on CIFAR-10 and achieved 64.47% test accuracy.
The trained model is integrated into the existing FastAPI application through a prediction endpoint.

## Docker deployment (for the assignment rubric)

Install Docker with Compose, then run from this repository:

```sh
docker compose up --build -d --wait
docker compose exec -T api python docker_smoke_test.py
```

Open http://localhost:8000/docs or
http://localhost:8000/gan/generate?num_samples=16&seed=42 .
The image includes the trained CNN, GAN, diffusion and energy models, GPT-2 with
both SFT/RL adapters, and the spaCy language model. GPT-2 is downloaded during
the first build; no model download is needed at runtime.
No host Python, GPU, training, or separate model download is needed. The first
build downloads dependencies and the language model, so allow several minutes.
The API binds to `0.0.0.0:8000` inside the container and publishes port 8000.
The Docker smoke test queries the actual server, including the original embedding
route, CNN prediction, GAN generation, diffusion generation, energy-based generation,
and GPT-2 text generation with both trained adapters.
Stop it with `docker compose down`.
Set `PORT` if host port 8000 is occupied. Docker uses CPU inference on either
supported Linux ARM64 or AMD64 hosts; the image builds for the host architecture.

## Assignment 3: MNIST GAN

The GAN follows the assigned 100-dimensional noise -> 7x7x128 -> 14x14x64 ->
28x28x1 generator architecture. `helper_lib/model.py`, `trainer.py`, and
`generator.py` implement the Module 6 reusable helpers. The existing CNN and
word-embedding endpoints are preserved.

```sh
uv sync
uv run python -m spacy download en_core_web_lg
uv run uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/gan/generate?num_samples=16&seed=42` for a PNG grid,
or use `/docs`. The original embedding route requires the spaCy model; install
it after `uv sync`, which may remove unlisted packages. Trained GAN weights and
sample grids are in `models/gan/`, so retraining is optional:

```sh
uv run python -m gan_assignment.train --epochs 20
uv run --extra test python verify_assignment3.py
```

The GAN is unconditional: it generates random digits rather than accepting a
chosen digit label. A fixed seed repeats the noise; it does not select a digit.
Included weights were trained for 20 epochs on all 60,000 MNIST training images.
Training losses and settings are recorded in `models/gan/training_metrics.json`.
GAN losses are not classification accuracy. Restart the API after retraining;
set `GAN_MODEL_PATH` to use a checkpoint in another location.

The repository did not contain the earlier Module 4 helper library. The added
`get_model` supports the new `GAN` and the existing `CNN`; unsupported model
names raise an error rather than returning an unrelated architecture.

## Assignment 4: CIFAR-10 diffusion and energy models

With the Docker server running, open:

- `http://localhost:8000/diffusion/generate?num_samples=4&seed=42`
- `http://localhost:8000/energy/generate?num_samples=4&seed=42&steps=200`

Both return RGB PNG grids. Health endpoints are `/diffusion/health` and
`/energy/health`. Existing endpoints are preserved. The models are unconditional:
there is no text prompt or class-label input. A seed repeats the random draw.
These compact classroom models produce low-fidelity textures and coarse color
structures; do not interpret the examples as high-quality object synthesis.

`generative_assignment/models.py` defines a time-conditioned U-Net and a scalar
CNN energy model. The assignment does not prescribe architectures, so both use
CIFAR-10's native 32x32 resolution. The U-Net has three downsampling stages,
sinusoidal timestep embeddings, GroupNorm and skip connections. It predicts
noise using MSE, a 100-step cosine schedule, and EMA inference weights. Sampling
uses DDPM posterior updates from Gaussian noise.

The energy model is trained with persistent contrastive divergence (95% replay,
5% fresh noise) and energy-magnitude regularization. Sampling starts from fresh
uniform noise and follows the negative input-energy gradient plus Gaussian
noise. This is a finite, clipped, low-temperature Langevin-style procedure with
independently tuned step/noise scales, not a claim of exact equilibrium samples.
Input gradients remain enabled during energy inference; model weights are frozen.

Reproduce training from the project root:

```sh
uv run python -m generative_assignment.train --model diffusion --epochs 12
uv run python -m generative_assignment.train --model energy --epochs 8
uv run --extra test python verify_assignment4.py
```

Both runs use all 50,000 CIFAR-10 training examples per epoch; the test set is not
used for training. Weights, loss histories and fixed-seed examples are under
`models/diffusion/` and `models/energy/`. Losses are not image-quality accuracy;
no FID/IS score is claimed. The API permits 1-16 images, and 1-500 energy steps.
Diffusion uses the checkpoint's fixed schedule. Restart the server after replacing
weights. `DIFFUSION_MODEL_PATH` and `ENERGY_MODEL_PATH` override checkpoint paths.
`helper_lib.get_model` also accepts `DIFFUSION` and `ENERGY`.

Implementation references: [DDPM scheduler](https://huggingface.co/docs/diffusers/en/api/schedulers/ddpm),
[energy-based model training tutorial](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial8/Deep_Energy_Models.html),
and [PyTorch autograd](https://docs.pytorch.org/docs/stable/autograd.html).

## Module 9 and Assignment 5: GPT-2 fine-tuning and RL

`POST /generate_with_llm` uses `openai-community/gpt2` with a trained LoRA adapter.
The Module 9 prerequisite is included: supervised fine-tuning on a fixed Nectar
subset (512 training and 64 held-out examples). The Assignment 5 stage continues
from that adapter using reinforcement learning to favor this format:

> A single-line answer of at least four words ending with a period.

The endpoint returns the decoded model continuation directly. It does not insert
a period, wrap the answer in a template, or retry until a compliant answer is found.
`format_ok` reports whether the actual output satisfies the rule; compliance is
learned and is not guaranteed. This small GPT-2 model can repeat itself or give
incorrect answers. Formatting reward does not measure factual correctness.

### Run with Docker

```bash
docker compose up --build -d --wait
docker compose exec -T api python docker_smoke_test.py
curl -X POST http://localhost:8000/generate_with_llm \
  -H 'Content-Type: application/json' \
  -d '{"start_word":"Why is the sky blue?","length":32,"stage":"rl"}'
```

Use `stage: "sft"` to compare the Module 9 model before RL. `start_word` is the
class activity's field name, but accepts a whole question. `length` is the maximum
number of new tokens (8-96), not a word count. The default is 32. `/llm/health`
checks whether the two adapters exist. `/docs` exposes both new routes.
All previously implemented embedding, CNN, GAN, diffusion and energy routes remain.
The earlier Module 3/7 text-generation endpoints were not present in this repository;
this change adds the Module 9 endpoint without inventing replacements for them.

The first Docker build downloads the pinned public GPT-2 base weights (about 500 MB)
and other dependencies, so internet access is needed during the build. The two
small trained adapters are committed here. Inference runs on CPU, offline, with no
API key or retraining. The base model is pinned to revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`; adapters are not standalone models.

### Reproduce training

```bash
uv sync --extra test
uv run python -m llm_assignment.train --stage sft --epochs 3
uv run python -m llm_assignment.train --stage rl --updates 400 --eval-count 32 --eval-offset 32 --learning-rate 0.0003 --kl-weight 0.005
uv run python verify_assignment5.py
```

Training chooses Apple MPS, CUDA or CPU automatically; use `--device cpu` to override.
The fixed subset is `training_data/nectar_subset.json`. It contains single-turn,
`good_natured` Nectar records with question lengths of 10-350 characters and the
lowest-rank answer per question. Questions are deduplicated before a seed-42 split.
This is a small classroom experiment, not full-dataset training. To redownload a
subset, run `python -m llm_assignment.prepare_data`; dataset-viewer ordering can
change, so use the committed snapshot for the recorded run. The SHA256 is recorded
in each model's training metrics. The 64-row test split is never used for updates.

SFT uses answer-only next-token cross-entropy, masking prompt and padding labels,
sequence length 128, batch size 4, AdamW learning rate 0.0003, and LoRA rank 8,
alpha 16, dropout 0, targeting GPT-2 attention/projection layers. Answers that exceed
the token budget are truncated. Validation loss covers all 64 held-out examples.

RL uses on-policy REINFORCE with four sampled continuations per training question,
a leave-one-out reward baseline, learning rate 0.0003, gradient clipping at 1,
and a sampled log-probability-ratio cost against the frozen SFT model (weight 0.005).
Each rollout samples from the full policy distribution at temperature 1, with no
forced tokens or top-k filtering. The loss sums log probabilities of generated
actions, includes the first EOS action, and masks later padding. Its reward is
0.5 for a terminal period, 0.25 for a single line, and 0.25 for at least four words;
empty output gets zero. The reported exact success metric requires all three.
Evaluation uses greedy decoding on a fixed held-out subset; training samples use
stochastic decoding. Report both separately. See the saved metrics for results.

The code separates data preparation, model loading, training, reward evaluation,
and API handling in `llm_assignment/`. `models/llm/sft` and `models/llm/rl` hold
adapter weights and actual training/evaluation logs. `verify_assignment5.py`
checks reward boundaries, EOS masks, supervised labels, the policy-gradient sign,
and API validation. The Docker smoke test also exercises real SFT/RL inference.

Sources and licenses:
- GPT-2 base model (MIT): https://huggingface.co/openai-community/gpt2
- Nectar data (Apache-2.0): https://huggingface.co/datasets/berkeley-nest/Nectar
- LoRA implementation: https://huggingface.co/docs/peft/en/package_reference/lora

### Recorded results

Supervised fine-tuning reduced answer-token validation loss from **2.568939 to
2.169663** on the 64 held-out Nectar examples. An exploratory 100-update RL pilot
improved format compliance from 2/32 to 4/32 on the first half of that split.
The final run restarted from SFT with 400 updates, learning rate 0.0003, and KL
weight 0.005. On the other 32 questions, greedy generation with at most 32 new
tokens improved from **2/32 (6.25%) to 31/32 (96.875%)** format compliance.
The pilot's questions were not reused for the final formatting evaluation;
neither half was used for parameter updates. Both halves were included in the
SFT validation loss above. These measurements were made on Apple MPS.

The RL model often gives generic responses such as "This would be a good question."
This illustrates reward optimization's limitation: it learned the requested
format, but the reward does not ensure useful or correct answers. All 32 raw
before/after responses, including the failure, are retained in the final metrics.
Training environment versions are recorded in `models/llm/training_environment.json`.
Exact retraining outputs may vary with hardware and library versions.
