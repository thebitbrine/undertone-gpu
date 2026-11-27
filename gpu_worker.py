"""Undertone GPU worker: runs inside the public image on a rented machine. Holds no secret of its own.

  env UT_API      https://api.bringnoise.com/v1/undertone/gpu   (where jobs come from and results go)
      UT_TOKEN    job token made for this machine when it was rented; dies with the run
      UT_GPU_ID   our name for this machine (for logs)
      UT_FAKE=1   no models: made-up words, for the local end-to-end proof

Loop: hello -> lease a few jobs -> for each: stream the episode's public audio in 1 MB chunks straight into ffmpeg
(16 kHz mono PCM in memory, nothing on disk) -> Parakeet TDT 0.6b v2 on the GPU -> Nemotron 3 diarization on the GPU
(the wav sits in /dev/shm for that step only) -> post words + segments back -> lease more. A heartbeat thread renews
the leases every 30 s. Stops by itself (and the container exits, so billing stops) when:
  the API says stop / the token is refused, the queue stays empty, or the API cannot be reached for 10 minutes.
"""
import os, sys, io, re, json, gzip, time, wave, hashlib, threading, subprocess, traceback, urllib.request, urllib.error, http.client
from concurrent.futures import ThreadPoolExecutor

API = os.environ.get("UT_API", "").rstrip("/")
TOKEN = os.environ.get("UT_TOKEN", "")
GPU_ID = os.environ.get("UT_GPU_ID", "gpu")
FAKE = os.environ.get("UT_FAKE") == "1"
FAKE_SPEED = float(os.environ.get("UT_FAKE_SPEED", "400"))       # fake mode: x realtime it pretends to run at
EXTRA = json.loads(os.environ.get("UT_EXTRA_HEADERS", "{}"))     # tests only (local, no backend in front)
NEMO = os.environ.get("UT_NEMO", "/opt/nemo/bin/nemo-speech")
DIAR_MODEL = os.environ.get("UT_DIAR_MODEL", "/models/Nemotron-3-Diarization.q8_0.gguf")
# NeMo's own libraries only for the nemo-speech process (global, they break ffmpeg: pilot Nov 27)
NEMO_ENV = dict(os.environ, LD_LIBRARY_PATH=":".join(x for x in (os.environ.get("UT_NEMO_LIBS", ""), os.environ.get("LD_LIBRARY_PATH", "")) if x))
SHM = os.environ.get("UT_SHM", "/dev/shm" if os.path.isdir("/dev/shm") else os.environ.get("TEMP", "/tmp"))
UA = "NoiseTranscribe/1.0 (+https://bringnoise.com)"
API_DEAD_S = int(os.environ.get("UT_API_DEAD_S", "600"))
JOB_MAX_S = int(os.environ.get("UT_JOB_MAX_S", "2700"))       # a job held longer is let go (its lease runs out)
EMPTY_TRIES = int(os.environ.get("UT_EMPTY_TRIES", "6"))
# ASR speed knobs. Nov 27 bench on rented RTX 3090s (3 episodes): the pilot's ~30-50x ASR step was mostly Silero VAD
# on CUDA (a GPU round trip per 32 ms frame). VAD on CPU: ~125x, words identical. 3 episodes in ASR at once: ~215x
# (4: 218x, 6: 222x). The batched decoder (fastasr) adds nothing once episodes overlap and moves 1 word in 4.4k: off.
BATCHED = os.environ.get("UT_BATCHED_DECODE", "0") == "1"      # fastasr: one decoder call per step for the whole VAD batch
VAD_CPU = os.environ.get("UT_VAD_CPU", "1") == "1"             # 0 = the pilot's setup (default provider = CUDA), bench only
VAD_BATCH = int(os.environ.get("UT_VAD_BATCH", "8"))           # segments encoded together (onnx-asr default, = the box)
ASR_SLOTS = int(os.environ.get("UT_ASR_SLOTS", "3"))           # episodes in the ASR step at once on one GPU
DIAR_SLOTS = int(os.environ.get("UT_DIAR_SLOTS", "1"))
MIN_PARALLEL = int(os.environ.get("UT_MIN_PARALLEL", ASR_SLOTS + DIAR_SLOTS + 2))   # in hand: every slot busy + two fetching ahead
PIPELINE = ("v1-gpu-fake:none" if FAKE else
            "v1-gpu:parakeet-tdt-0.6b-v2-fp32-cuda" + ("-batched" if BATCHED else "") + "+silero"
            "|nemotron-3-diarization-q8-offline-cuda") + "|rules-2"

state = {"last_ok": time.time(), "stop": False, "bytes": 0, "inhand": {}, "gone": set(), "done": 0}
lock = threading.Lock()
asr_slots = threading.BoundedSemaphore(ASR_SLOTS)     # fetch/decode of other episodes run meanwhile
diar_slots = threading.BoundedSemaphore(DIAR_SLOTS)


def log(*a):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), f"[{GPU_ID}]", *a, flush=True)


class Stop(Exception):
    pass


def api(path, body=None, gz=False, tries=5):
    data = json.dumps(body or {}).encode()
    headers = {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json", "User-Agent": "undertone-gpu/1.0",
               "X-Noise-Client": "undertone-gpu", **EXTRA}   # X-Noise-Client: Noise refuses writes without it (CSRF guard)
    if gz:
        data = gzip.compress(data, 6)
        headers["Content-Encoding"] = "gzip"
    for i in range(tries):
        try:
            req = urllib.request.Request(API + path, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as r:
                env = json.loads(r.read() or b"{}")
            state["last_ok"] = time.time()
            return env.get("data")
        except urllib.error.HTTPError as x:
            text = x.read().decode("utf-8", "replace")[:300]
            if x.code in (401, 403):
                raise Stop(f"{x.code} {text}")
            if x.code == 409:
                return {"conflict": True, "text": text}
            if x.code < 500 and x.code != 429:
                raise RuntimeError(f"api {path} {x.code} {text}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as x:
            log("api", path, "unreachable:", x)
        if time.time() - state["last_ok"] > API_DEAD_S:
            raise Stop("API unreachable for too long")
        time.sleep(min(60, 3 * 2 ** i))
    raise RuntimeError(f"api {path} failed after {tries} tries")


# ---------------------------------------------------------------- audio: stream in chunks, decode in memory

def stream_pcm(url, eid):
    """Public audio URL -> 16 kHz mono s16le bytes, without writing the file anywhere. A cut download is resumed
    with Range; a dead Chartable prefix is cut off and the rest of the URL tried (as on the box)."""
    tries = [url]
    m = re.match(r"https?://chrt\.fm/track/[^/]+/(.+)$", url)
    if m:
        tries.append("https://" + m.group(1))
    last = None
    for u in tries:
        try:
            return _stream_once(u, eid)
        except Exception as x:
            last = x
    raise last


def _stream_once(url, eid):
    ff = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = bytearray()
    err = []
    def pull():
        for b in iter_read(ff.stdout):
            out.extend(b)
    t1 = threading.Thread(target=pull, daemon=True)
    t2 = threading.Thread(target=lambda: err.append(ff.stderr.read()), daemon=True)
    t1.start(); t2.start()
    h = hashlib.sha256()
    got, final, heads, total = 0, url, {}, None
    try:
        for attempt in range(6):
            # a cut connection can look like a clean end of file: the length the server announced decides
            req = urllib.request.Request(final if got else url, headers={"User-Agent": UA, **({"Range": f"bytes={got}-"} if got else {})})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    if got and r.status != 206:
                        raise RuntimeError("server ignored Range on resume")
                    final, heads = r.geturl(), {k.lower(): v for k, v in r.headers.items()}
                    if total is None:
                        cr = heads.get("content-range", "")
                        if "/" in cr and cr.split("/")[-1].isdigit():
                            total = int(cr.split("/")[-1])
                        elif heads.get("content-length", "").isdigit() and not got:
                            total = int(heads["content-length"])
                    while True:
                        if eid in state["gone"]:
                            raise RuntimeError("lease lost")
                        b = r.read(1 << 20)
                        if not b:
                            break
                        h.update(b)
                        got += len(b)
                        with lock:
                            state["bytes"] += len(b)
                        ff.stdin.write(b)
            except urllib.error.HTTPError as x:
                if not got or attempt == 5:
                    raise RuntimeError(f"fetch failed: HTTP {x.code}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as x:
                if attempt == 5:
                    raise RuntimeError(f"fetch failed: {x}")
            if total is None or got >= total:
                break
            log(f"{eid}: download cut at {got} of {total} bytes; resuming")
            time.sleep(2)
        if total is not None and got < total:
            raise RuntimeError(f"fetch failed: got {got} of {total} bytes")
        ff.stdin.close()
    except BrokenPipeError:
        pass
    ff.wait(timeout=600)
    t1.join(); t2.join()
    if ff.returncode != 0 or len(out) < 32000:
        raise RuntimeError("ffmpeg failed: " + (err[0] if err else b"").decode("utf-8", "replace")[-300:])
    facts = {"final_url": final, "etag": heads.get("etag"), "last_modified": heads.get("last-modified"), "bytes": got,
             "sha256": h.hexdigest(), "duration_s": round(len(out) / 32000.0, 2),
             "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return bytes(out), facts


def iter_read(f):
    while True:
        b = f.read(1 << 20)
        if not b:
            return
        yield b


# ---------------------------------------------------------------- models (same as the box, on the GPU)

_asr = None


def asr_model():
    global _asr
    if _asr is None:
        import onnx_asr, onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()            # CUDA/cuDNN from the nvidia-* wheels in the image
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise Stop("no CUDA provider in onnxruntime: not taking work on CPU")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if BATCHED:
            import fastasr
            fastasr.install()
        # plain folders baked into the image (UT_ASR_DIR / UT_VAD_DIR); unset = Hugging Face download (local tests)
        m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2", os.environ.get("UT_ASR_DIR") or None, providers=providers)
        # VAD on CPU, one thread: Silero makes one call per 32 ms frame (~112k per audio hour). Left to the default
        # provider it ran on CUDA, a GPU round trip per frame (Nov 27 bench). Same model, same segments.
        if VAD_CPU:
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            vad = onnx_asr.load_vad("silero", os.environ.get("UT_VAD_DIR") or None, providers=["CPUExecutionProvider"], sess_options=so)
        else:
            vad = onnx_asr.load_vad("silero", os.environ.get("UT_VAD_DIR") or None)
        _asr = m.with_vad(vad, batch_size=VAD_BATCH).with_timestamps()
    return _asr


def transcribe(pcm):
    """Same token -> word joining as worker.py transcribe(), so words come out shaped the same."""
    import numpy as np
    wav = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    words = []
    for r in asr_model().recognize(wav, sample_rate=16000):
        cur = None
        for tok, ts in zip(r.tokens or [], r.timestamps or []):
            t = r.start + float(ts)
            if cur is None or tok.startswith(" ") or tok.startswith("▁"):
                if cur and cur[0]:
                    words.append(cur)
                cur = [tok.strip(" ▁"), round(t, 2), round(t + 0.08, 2)]
            else:
                cur[0] += tok
                cur[2] = round(t + 0.08, 2)
        if cur and cur[0]:
            words.append(cur)
    return words


def diarize(pcm, eid):
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", eid)[:100]
    wav_p, rttm = os.path.join(SHM, safe + ".wav"), os.path.join(SHM, safe + ".rttm")
    try:
        with wave.open(wav_p, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
        for dev in ("cuda", "cpu"):
            r = subprocess.run([NEMO, "diarize", wav_p, "--device", dev, "--model", DIAR_MODEL, "--preset", "v3-offline", "--format", "rttm",
                                "--force", "--output", rttm], capture_output=True, timeout=3 * 3600, env=NEMO_ENV)
            if r.returncode == 0 and os.path.exists(rttm):
                break
            log(f"diarize on {dev} failed:", r.stderr.decode("utf-8", "replace")[-300:])
        else:
            raise RuntimeError("diarize failed on cuda and cpu")
        segs = []
        for line in open(rttm):
            f = line.split()
            if f and f[0] == "SPEAKER":
                segs.append([round(float(f[3]), 2), round(float(f[3]) + float(f[4]), 2), f[7]])
        return segs
    finally:
        for p in (wav_p, rttm):
            if os.path.exists(p):
                os.remove(p)


def fake_models(pcm):
    dur = len(pcm) / 32000.0
    time.sleep(dur / FAKE_SPEED)
    words = [[f"w{i}", round(i * 0.4, 2), round(i * 0.4 + 0.3, 2)] for i in range(int(dur / 0.4))]
    segs = [[float(s), float(min(dur, s + 20)), f"spk{(s // 20) % 2}"] for s in range(0, int(dur), 20)]
    return words, segs


# ---------------------------------------------------------------- one job

def work(j, max_feed_s):
    eid = j["episode_id"]
    t0 = time.time()
    try:
        state["inhand"][eid] = {"episode_id": eid, "lease_id": j["lease_id"], "stage": "fetch", "_t": time.time()}
        pcm, facts = stream_pcm(j["url"], eid)
        if FAKE and os.environ.get("UT_FAKE_BROKEN") == "1":
            raise RuntimeError("fake: this machine fails every job (test)")
        dur = facts["duration_s"]
        if dur < 20 or dur > max_feed_s:
            api(f"/fail/{eid}", {"lease_id": j["lease_id"], "skip": True, "pipeline": PIPELINE,
                                 "error": "shorter than 20 s" if dur < 20 else f"longer than {max_feed_s / 3600:g} h"})
            return
        t1 = time.time()
        state["inhand"][eid]["stage"] = "asr"
        # each model step is timed from inside its slot, so waiting for the GPU is not counted as ASR/diar time
        if FAKE:
            with asr_slots:
                ta = time.time()
                words, segs = fake_models(pcm)
                asr_s, diar_s = time.time() - ta, 0.0
        else:
            with asr_slots:
                ta = time.time()
                words = transcribe(pcm)
                asr_s = time.time() - ta
            state["inhand"][eid]["stage"] = "diar"
            with diar_slots:
                td = time.time()
                segs = diarize(pcm, eid)
                diar_s = time.time() - td
        t3 = time.time()
        del pcm
        if eid in state["gone"]:
            log("lease lost while working on", eid, "- dropping it")
            return
        state["inhand"][eid]["stage"] = "post"
        r = api(f"/result/{eid}", {"lease_id": j["lease_id"], "pipeline": PIPELINE, "facts": facts, "words": words, "segments": segs,
                                   "timings": {"fetch_s": round(t1 - t0, 1), "asr_s": round(asr_s, 1), "diar_s": round(diar_s, 1),
                                               "total_s": round(time.time() - t0, 1)}}, gz=True)
        if r and r.get("conflict"):
            log("result for", eid, "refused (already done elsewhere)")
        else:
            state["done"] += 1
            log(f"done {eid}: {dur / 60:.0f} min, {len(words)} words, fetch {t1 - t0:.0f}s gpu {t3 - t1:.0f}s = {dur / max(0.1, time.time() - t0):.0f}x")
    except Stop:
        raise
    except Exception as x:
        log("job", eid, "failed:", x)
        try:
            api(f"/fail/{eid}", {"lease_id": j["lease_id"], "pipeline": PIPELINE, "error": str(x)[:400]})
        except Stop:
            raise
        except Exception:
            pass
    finally:
        state["inhand"].pop(eid, None)


def heartbeat(every):
    while not state["stop"]:
        time.sleep(every)
        try:
            held = []
            for it in list(state["inhand"].values()):
                if time.time() - it.get("_t", time.time()) > JOB_MAX_S:
                    if it["episode_id"] not in state["gone"]:
                        log("job", it["episode_id"], "stuck too long: letting its lease run out")
                    state["gone"].add(it["episode_id"])
                else:
                    held.append({k: v for k, v in it.items() if not k.startswith("_")})
            r = api("/heartbeat", {"jobs": held, "stats": {"bytes": state["bytes"], "done": state["done"]}}, tries=2)
            if r:
                state["gone"].update(r.get("gone") or [])
                if r.get("stop"):
                    log("API says stop")
                    state["stop"] = True
        except Stop as x:
            log("heartbeat refused:", x)
            state["stop"] = True
        except Exception as x:
            log("heartbeat failed:", x)
        if time.time() - state["last_ok"] > API_DEAD_S:
            log("API silent for too long: stopping")
            state["stop"] = True


def bench():
    """UT_BENCH=1: no queue, no token. Runs bench_asr.py on UT_BENCH_URLS (space separated) and prints to the log,
    then idles so the log can be read before the machine is destroyed by whoever rented it."""
    import base64      # URLs carry & ? = : base64 of newline-separated URLs survives Vast's '-e K=V' env string
    b64 = os.environ.get("UT_BENCH_URLS_B64")
    urls = base64.b64decode(b64).decode().split() if b64 else os.environ.get("UT_BENCH_URLS", "").split()
    cmd = [sys.executable, "-u", "/app/bench_asr.py", os.environ.get("UT_ASR_DIR", ""), os.environ.get("UT_VAD_DIR", ""),
           *urls, "--configs=" + os.environ.get("UT_BENCH_CONFIGS", "old,vadcpu,b16,b32,s2,s3"),
           "--dump=" + os.environ.get("UT_BENCH_DUMP", "")]
    log("bench:", " ".join(cmd[2:4]), "configs", cmd[-2])
    r = subprocess.run(cmd)
    log("BENCH DONE rc", r.returncode)
    while True:
        time.sleep(3600)


def bench_e2e():
    """UT_BENCH=e2e: the real per-episode path (stream fetch + ffmpeg, ASR in its slots, diarization in its slot), no
    queue, over UT_BENCH_URLS_B64. Two passes on the same machine:
      pilot: VAD on the default provider (CUDA), ONE model step at a time (ASR and diarization share one lock, like
             the pilot's gpu_lock), 3 episodes in hand, the URLs once;
      new:   VAD on CPU, ASR_SLOTS episodes in ASR + 1 in diarization, MIN_PARALLEL in hand, the URLs UT_BENCH_REPEAT times.
    Prints audio hours / wall = x realtime per pass, then idles until destroyed."""
    global _asr, VAD_CPU, asr_slots, diar_slots
    import base64
    from concurrent.futures import ThreadPoolExecutor
    base = base64.b64decode(os.environ["UT_BENCH_URLS_B64"]).decode().split()
    passes = os.environ.get("UT_BENCH_PASSES", "pilot,new").split(",")
    for name in passes:
        if name == "pilot":
            VAD_CPU, _asr = False, None
            asr_slots = diar_slots = threading.BoundedSemaphore(1)
            hand, urls = 3, base
        else:
            VAD_CPU, _asr = True, None
            asr_slots, diar_slots = threading.BoundedSemaphore(ASR_SLOTS), threading.BoundedSemaphore(DIAR_SLOTS)
            hand, urls = MIN_PARALLEL, base * int(os.environ.get("UT_BENCH_REPEAT", "4"))
        asr_model()
        log(f"e2e pass {name}: {len(urls)} episodes, in hand {hand}, VAD {'cpu' if VAD_CPU else 'default'}")
        done = []

        def one(i, url):
            t0 = time.time()
            pcm, facts = stream_pcm(url, f"bench-{i}")
            t1 = time.time()
            with asr_slots:
                ta = time.time(); words = transcribe(pcm); asr_s = time.time() - ta
            with diar_slots:
                td = time.time(); segs = diarize(pcm, f"bench-{i}"); diar_s = time.time() - td
            done.append(facts["duration_s"])
            log(f"e2e {name} ep {i}: {facts['duration_s'] / 60:.1f} min fetch {t1 - t0:.1f}s asr {asr_s:.1f}s diar {diar_s:.1f}s "
                f"words {len(words)} speakers {len({s[2] for s in segs})}")
        t = time.time()
        with ThreadPoolExecutor(max_workers=hand) as pool:
            for f in [pool.submit(one, i, u) for i, u in enumerate(urls)]:
                try:
                    f.result()
                except Exception as x:
                    log("e2e episode failed:", x)
        wall = time.time() - t
        log(f"E2E RESULT {name}: {len(done)} episodes {sum(done) / 3600:.2f} h audio in {wall:.0f}s = "
            f"{sum(done) / wall:.1f}x realtime")
    log("BENCH DONE")
    while True:
        time.sleep(3600)


def main():
    if os.environ.get("UT_BENCH") == "1":
        return bench()
    if os.environ.get("UT_BENCH") == "e2e":
        return bench_e2e()
    if not API or not TOKEN:
        sys.exit("UT_API and UT_TOKEN are required")
    info = {"gpu": GPU_ID, "pipeline": PIPELINE, "fake": FAKE}
    if not FAKE:
        try:
            info["nvidia"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                            capture_output=True, timeout=30).stdout.decode().strip()
        except Exception as x:
            info["nvidia"] = f"nvidia-smi failed: {x}"
        t = time.time()
        try:
            asr_model()                   # load before taking work: a broken GPU never holds a lease
        except Exception as x:
            log("model load failed:", x)
            try:
                api("/bye", {"why": f"model load failed: {x}"[:300]}, tries=2)
            except Exception:
                pass
            return 3
        info["asr_load_s"] = round(time.time() - t, 1)
    try:
        cfg = api("/hello", info)
    except Stop as x:
        log("hello refused:", x)
        return 2
    log("hello ok:", cfg)
    every, batch, par, max_feed = cfg["heartbeat_s"], cfg["batch"], cfg["parallel"], cfg["max_feed_s"]
    par = max(par, MIN_PARALLEL)      # the box's 'parallel' predates ASR slots; fewer would leave slots idle
    threading.Thread(target=heartbeat, args=(every,), daemon=True).start()
    pool = ThreadPoolExecutor(max_workers=par)
    futs, empty, why = [], 0, "stopped"
    try:
        while not state["stop"]:
            for f in futs:
                if f.done() and isinstance(f.exception(), Stop):
                    raise f.exception()
            futs = [f for f in futs if not f.done()]
            room = par + 1 - len(futs)            # keep one job fetching ahead
            if room <= 0:
                time.sleep(1)
                continue
            r = api("/lease", {"n": min(batch, room)})
            if r.get("stop"):
                why = "run stopping"
                break
            got = r.get("jobs") or []
            if not got:
                if futs:
                    time.sleep(5)
                    continue
                empty += 1
                if empty >= EMPTY_TRIES:
                    why = "queue empty"
                    break
                time.sleep(20)
                continue
            empty = 0
            for j in got:
                futs.append(pool.submit(work, j, max_feed))
        state["stop"] = True
        pool.shutdown(wait=why == "queue empty", cancel_futures=True)
    except Stop as x:
        why = f"refused: {x}"
    except Exception:
        why = "crash: " + traceback.format_exc()[-300:]
        log(why)
    state["stop"] = True
    try:
        api("/bye", {"why": why, "done": state["done"]}, tries=2)
    except Exception:
        pass
    log("exit:", why, f"({state['done']} done)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
