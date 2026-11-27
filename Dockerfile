# Undertone GPU worker: public image, no secrets inside. A rented machine runs it with three env vars
# (UT_API, UT_TOKEN, UT_GPU_ID) and nothing else; the job token is made per machine and dies with its run.
# Same models as the Noise box: Parakeet TDT 0.6b v2 (onnx-asr 0.12.0, fp32 on CUDA) + Silero VAD,
# Nemotron 3 diarization q8_0 through NeMo-Speech.cpp 0.3.0 (prebuilt CUDA release). Everything is baked in:
# no model download at start, nothing written to the host disk while working (audio stays in memory / /dev/shm).
FROM python:3.11-slim-bookworm

ARG NEMO_VER=0.3.0
ENV PYTHONUNBUFFERED=1 HF_HOME=/models/hf PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates curl bzip2 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# onnxruntime-gpu 1.32.0 = the box's onnxruntime version; [cuda,cudnn] brings the CUDA 13 runtime as wheels
RUN pip install "onnx-asr[hub]==0.12.0" "onnxruntime-gpu[cuda,cudnn]==1.32.0" "numpy==2.4.6"

# models, fetched once at build time into plain folders: onnxruntime 1.32 refuses an fp32 model whose external
# weights file sits elsewhere in the Hugging Face cache ("external data path escapes model directory")
RUN python -c "from huggingface_hub import snapshot_download as d; d('istupakov/parakeet-tdt-0.6b-v2-onnx', local_dir='/models/parakeet', ignore_patterns=['*int8*']); d('istupakov/silero-vad-onnx', local_dir='/models/silero')" \
 && python -c "import onnx_asr; onnx_asr.load_model('nemo-parakeet-tdt-0.6b-v2', '/models/parakeet', providers=['CPUExecutionProvider']); onnx_asr.load_vad('silero', '/models/silero', providers=['CPUExecutionProvider']); print('models load')" \
 && curl -fsSL -o /models/Nemotron-3-Diarization.q8_0.gguf \
      https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/main/Nemotron-3-Diarization.q8_0.gguf \
 && rm -rf /models/parakeet/.cache /models/silero/.cache && ls -la /models /models/parakeet /models/silero

# NeMo-Speech.cpp, NVIDIA's prebuilt CUDA release, checked against its published sha256
RUN cd /tmp && f=nemo-speech-${NEMO_VER}-linux-x86_64-cuda.tar.gz \
 && curl -fsSL -o $f https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v${NEMO_VER}/$f \
 && curl -fsSL -o $f.sha256 https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v${NEMO_VER}/$f.sha256 \
 && echo "$(cut -d' ' -f1 $f.sha256)  $f" | sha256sum -c - \
 && mkdir -p /opt/nemo && tar -xzf $f -C /opt/nemo --strip-components=1 && rm -f $f $f.sha256 \
 && ls -la /opt/nemo /opt/nemo/bin

ENV HF_HUB_OFFLINE=1 UT_ASR_DIR=/models/parakeet UT_VAD_DIR=/models/silero UT_NEMO=/opt/nemo/bin/nemo-speech UT_DIAR_MODEL=/models/Nemotron-3-Diarization.q8_0.gguf \
    UT_NEMO_LIBS=/opt/nemo/lib:/opt/nemo/lib64
# NOT a global LD_LIBRARY_PATH: NeMo's bundled libstdc++ is older than Debian's and breaks ffmpeg (pilot, Nov 27).
# gpu_worker.py hands UT_NEMO_LIBS to the nemo-speech process only.

COPY gpu_worker.py fastasr.py bench_asr.py /app/
WORKDIR /app
ENTRYPOINT ["python", "-u", "/app/gpu_worker.py"]
