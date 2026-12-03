FROM python:3.13-slim-bookworm AS dependencies

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU wheels avoid a CUDA/GPU requirement on the instructor's machine.
RUN python -m pip install --no-cache-dir \
    torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cpu
COPY requirements-docker.txt ./
RUN python -m pip install --no-cache-dir -r requirements-docker.txt \
    && python -m pip check

# Pin and download the public base model during build, never at inference time.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('openai-community/gpt2', revision='607a30d783dfa663caf39e06633721c8d4cfcd7e', local_dir='/app/models/gpt2_base', allow_patterns=['config.json','generation_config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt'])"
RUN chmod -R a+rX /app/models/gpt2_base
ENV LLM_BASE_MODEL=/app/models/gpt2_base HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

FROM dependencies AS runtime
COPY main.py docker_smoke_test.py ./
COPY cnn_assignment/ ./cnn_assignment/
COPY gan_assignment/ ./gan_assignment/
COPY generative_assignment/ ./generative_assignment/
COPY llm_assignment/ ./llm_assignment/
COPY models/llm/ ./models/llm/
RUN chmod -R a+rX ./models/llm
COPY helper_lib/ ./helper_lib/
COPY models/cifar10_cnn.pt models/example_cifar10.png ./models/
COPY models/gan/mnist_gan.pt ./models/gan/
COPY models/diffusion/cifar10.pt ./models/diffusion/
COPY models/energy/cifar10.pt ./models/energy/

RUN python -c "from llm_assignment.common import load; load('sft'); load('rl'); print('GPT-2 adapters load successfully')"

# Verify bundled model files and the old embedding dependency during the build.
RUN python -c "import main; from cnn_assignment.api import load_model, checkpoint_path; from gan_assignment.api import load_generator, checkpoint_path as gan_path; from generative_assignment.api import load_model as load_new, checkpoint_path as new_path; load_model(str(checkpoint_path())); load_generator(str(gan_path())); [load_new(k,str(new_path(k))) for k in ('diffusion','energy')]; print('All bundled models load successfully')" \
    && useradd --create-home --uid 10001 appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=12 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=3)" || exit 1
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
