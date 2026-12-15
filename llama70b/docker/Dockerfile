# Image for the Llama 3.3 70B remake on Runpod. Build from llama70b/:
#   docker build -f docker/Dockerfile -t llama70b-capitals:<tag> .
# Code lives in /opt/job; /workspace is the pod's persistent volume (HF cache + outputs), so a
# stopped pod keeps the 141 GB of weights.
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/hf_cache \
    HF_HUB_DISABLE_PROGRESS_BARS=1

COPY docker/requirements.txt /opt/job/requirements.txt
# torch lives in the system Python of this base image (PEP 668 marker): install next to it
RUN pip install --no-cache-dir --break-system-packages -r /opt/job/requirements.txt \
    && python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/runpod/runpodctl/releases/latest/download/runpodctl-linux-amd64', '/usr/local/bin/runpodctl')" \
    && chmod +x /usr/local/bin/runpodctl

COPY *.py capitals_full.csv llama_config_smoke1b.json /opt/job/
COPY docker/run_stage.sh /opt/job/run_stage.sh
WORKDIR /opt/job
CMD ["bash", "/opt/job/run_stage.sh"]
# Smoke test on any GPUs (Llama-3.2-1B, not gated):
#   SMOKE=1 MODEL_NAME=meta-llama/Llama-3.2-1B HF_SOURCE=unsloth/Llama-3.2-1B OUT_DIR=/workspace/smoke STAGES="stage1 stage2"
