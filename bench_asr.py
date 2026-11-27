"""ASR step bench: the pilot's setup vs the tuned setup, same model, same audio, on one GPU.

  python bench_asr.py <parakeet_dir> <silero_dir> <audio path or URL...> [--configs old,vadcpu,b16,...] [--cpu]
                      [--slots-on=FIRST|ALL] [--dump=old,b32] [--clip=SECONDS]

Configs (name: decoder / VAD provider / VAD batch / max segment s / episodes at once):
  old      reference onnx-asr loop, VAD on the default provider (CUDA in the image), batch 8, 20 s, 1  = pilot 1+2
  vadcpu   reference loop, VAD on CPU, batch 8, 20 s, 1
  b16      batched decoder (fastasr), VAD CPU, batch 16, 20 s, 1
  b32      batched decoder, VAD CPU, batch 32, 20 s, 1
  b32l30   batched decoder, VAD CPU, batch 32, 30 s segments, 1
  s2 / s3 / s4   b32 with 2 / 3 / 4 episodes at once (copies of the same audio, total throughput)
Per config: seconds, x realtime, VAD-only seconds (first run), word diff vs 'old' (identical tokens expected for
the batched decoder at equal segments). --dump prints words of the listed configs as 'WORDS <cfg> <clip> <b64 gz json>'
lines, so a rented machine with no SSH can hand them back through its log.
"""
import sys, os, time, json, subprocess, difflib, re, threading, base64, gzip, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import onnxruntime as ort
import onnx_asr
import fastasr

UA = "NoiseTranscribe/1.0 (+https://bringnoise.com)"
CONFIGS = {
    "old":    dict(dec="ref", vad="default", bs=8,  maxs=20, slots=1),
    "vadcpu": dict(dec="ref", vad="cpu",     bs=8,  maxs=20, slots=1),
    "b16":    dict(dec="bat", vad="cpu",     bs=16, maxs=20, slots=1),
    "b32":    dict(dec="bat", vad="cpu",     bs=32, maxs=20, slots=1),
    "b32l30": dict(dec="bat", vad="cpu",     bs=32, maxs=30, slots=1),
    "s2":     dict(dec="bat", vad="cpu",     bs=32, maxs=20, slots=2),
    "s3":     dict(dec="bat", vad="cpu",     bs=32, maxs=20, slots=3),
    "s4":     dict(dec="bat", vad="cpu",     bs=32, maxs=20, slots=4),
    "s2b16":  dict(dec="bat", vad="cpu",     bs=16, maxs=20, slots=2),
    "s3b16":  dict(dec="bat", vad="cpu",     bs=16, maxs=20, slots=3),
    "s4b16":  dict(dec="bat", vad="cpu",     bs=16, maxs=20, slots=4),
    "s4b8":   dict(dec="bat", vad="cpu",     bs=8,  maxs=20, slots=4),
    "s6b8":   dict(dec="bat", vad="cpu",     bs=8,  maxs=20, slots=6),
    "s3ref":  dict(dec="ref", vad="cpu",     bs=8,  maxs=20, slots=3),
    "s4ref":  dict(dec="ref", vad="cpu",     bs=8,  maxs=20, slots=4),
    "s6ref":  dict(dec="ref", vad="cpu",     bs=8,  maxs=20, slots=6),
}


def pcm(path):
    src = path
    if path.startswith("http"):
        src = "pipe:0"
        req = urllib.request.Request(path, headers={"User-Agent": UA})
        data = urllib.request.urlopen(req, timeout=300).read()
        import hashlib     # hosts insert ads per download: same sha as the box's copy = same audio as its CPU words
        print(f"fetched {len(data)} bytes sha256 {hashlib.sha256(data).hexdigest()}", flush=True)
    else:
        data = None
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", src, "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                       input=data, capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def words_of(results):
    """Same token -> word joining as gpu_worker.transcribe / worker.transcribe."""
    words = []
    for r in results:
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


def norm(ws):
    return [re.sub(r"[^\w']", "", w[0].lower()) for w in ws if re.sub(r"[^\w']", "", w[0])]


def diff_rate(ref, hyp):
    a, b = norm(ref), norm(hyp)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    err = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
    return err / max(1, len(a))


def gpu_info():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,temperature.gpu,power.draw,utilization.gpu,memory.used",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as x:
        return f"nvidia-smi: {x}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else "1") for a in sys.argv[1:] if a.startswith("--")}
    pdir, sdir, audios = args[0], args[1], args[2:]
    cpu = "--cpu" in opts
    names = opts.get("--configs", "old,vadcpu,b16,b32,b32l30,s2,s3").split(",")
    dump = set(filter(None, opts.get("--dump", "").split(",")))
    slots_all = opts.get("--slots-on", "FIRST") == "ALL"
    clip = float(opts.get("--clip", "0"))
    if not cpu and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    prov = ["CPUExecutionProvider"] if cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    print("providers available:", ort.get_available_providers(), "using:", prov[0], "| gpu:", gpu_info(), flush=True)
    t0 = time.time()
    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2", pdir, providers=prov)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1       # tiny model, one call per 32 ms frame: thread pools only cost; slots run side by side
    so.inter_op_num_threads = 1
    vads = {"default": onnx_asr.load_vad("silero", sdir, providers=prov),
            "cpu": onnx_asr.load_vad("silero", sdir, providers=["CPUExecutionProvider"], sess_options=so)}
    print(f"load {time.time() - t0:.1f}s", flush=True)
    out = {"gpu": gpu_info(), "clips": {}}
    for n, path in enumerate(audios):
        wav = pcm(path)
        if clip:
            wav = wav[:int(16000 * clip)]
        dur = len(wav) / 16000
        name = f"ep{n + 1}"
        print(f"\n== {name} {dur / 60:.1f} min  {path[:90]}", flush=True)
        res = out["clips"][name] = {"dur": dur, "src": path}
        # warm-up: CUDA kernels / cuDNN algos for both decoders
        for d in ("ref", "bat"):
            (fastasr.install if d == "bat" else fastasr.reference)()
            list(model.with_vad(vads["cpu"], batch_size=8).with_timestamps().recognize(wav[:16000 * 30], sample_rate=16000))
        # VAD alone, both providers (how much of the step is the VAD's per-frame loop)
        for v in ("default", "cpu"):
            t = time.time(); segs = list(next(iter(vads[v].segment_batch(wav[None, :], np.array([len(wav)]), 16000)))); tv = time.time() - t
            res[f"vad_{v}_s"] = tv
            print(f"VAD only {v:>7}: {tv:7.1f}s  {dur / tv:7.1f}x  {len(segs)} segments", flush=True)
        base = None
        for cname in names:
            c = CONFIGS[cname]
            if c["slots"] > 1 and n > 0 and not slots_all:
                continue
            (fastasr.install if c["dec"] == "bat" else fastasr.reference)()
            asr = model.with_vad(vads[c["vad"]], batch_size=c["bs"], max_speech_duration_s=c["maxs"]).with_timestamps()
            outs = [None] * c["slots"]

            errs = []

            def one(i):
                try:
                    outs[i] = words_of(asr.recognize(wav, sample_rate=16000))
                except Exception as x:          # e.g. GPU out of memory: report, go on with the next config
                    errs.append(f"{type(x).__name__}: {str(x)[-200:]}")
            th = [threading.Thread(target=one, args=(i,)) for i in range(c["slots"])]
            g0 = gpu_info()
            t = time.time()
            for x in th: x.start()
            for x in th: x.join()
            tt = time.time() - t
            g1 = gpu_info()
            if errs or any(o is None for o in outs):
                res[cname] = {"error": errs[:1]}
                print(f"{cname:>7}: FAILED {errs[:1]} | gpu after [{g1}]", flush=True)
                continue
            words = outs[0]
            if base is None:
                base = words
            x = c["slots"] * dur / tt
            rate = diff_rate(base, words)
            same = [w[0] for w in base] == [w[0] for w in words]
            slots_same = all([w[0] for w in o] == [w[0] for w in words] for o in outs)
            res[cname] = {"s": round(tt, 2), "x": round(x, 1), "words": len(words), "diff_vs_first": round(rate, 5),
                          "identical_to_first": same, "slots_identical": slots_same}
            print(f"{cname:>7}: {tt:7.1f}s  {x:7.1f}x total  {len(words)} words  diff vs {names[0]} {rate * 100:.3f}%"
                  f"  identical {same}  slots same {slots_same}  | gpu before [{g0}] after [{g1}]", flush=True)
            if cname in dump:
                blob = base64.b64encode(gzip.compress(json.dumps(words).encode())).decode()
                parts = [blob[i:i + 400] for i in range(0, len(blob), 400)]     # Vast's log cuts lines at ~500 chars
                for i, part in enumerate(parts):
                    print(f"WORDS {cname} {name} {i} {len(parts)} {part}", flush=True)
        fastasr.reference()
    print("\nJSON " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
