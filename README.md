# undertone-gpu

The GPU worker image for Undertone (Noise's transcript layer). A rented GPU runs this image; it pulls episode jobs
from Noise's API, streams each episode's public podcast audio in chunks (nothing written to disk), transcribes it
(NVIDIA Parakeet TDT 0.6b v2) and diarizes it (NVIDIA Nemotron 3 Diarization via NeMo-Speech.cpp) on the GPU, and
posts words with times and speaker segments back. Then it pulls the next job.

- No secrets in the image. A machine is started with `UT_API`, `UT_TOKEN` (a job token made for that one machine,
  valid only for its run) and `UT_GPU_ID`.
- It stops by itself (the container exits) when the run is over, the token is refused, the queue stays empty, or
  the API cannot be reached for 10 minutes. The machine is destroyed from Noise's side as well.

Image: `ghcr.io/thebitbrine/undertone-gpu:latest` (built by `.github/workflows/image.yml` on every push).

Models and their licences: Parakeet TDT 0.6b v2 (CC-BY-4.0, NVIDIA; ONNX export by istupakov), Silero VAD (MIT),
Nemotron 3 Diarization (NVIDIA Open Model License), NeMo-Speech.cpp (Apache-2.0).
