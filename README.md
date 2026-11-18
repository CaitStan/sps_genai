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
The image includes the trained CNN, GAN, diffusion and energy models, plus the spaCy language model.
No host Python, GPU, training, or separate model download is needed. The first
build downloads dependencies and the language model, so allow several minutes.
The API binds to `0.0.0.0:8000` inside the container and publishes port 8000.
The Docker smoke test queries the actual server, including the original embedding
route, CNN prediction, GAN generation, diffusion generation, and energy-based generation.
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
