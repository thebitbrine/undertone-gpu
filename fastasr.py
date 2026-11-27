"""Batched greedy TDT decoding for onnx-asr 0.12 (Parakeet TDT), a drop-in for NemoConformerTdt._decoding.

Why: onnx-asr decodes each VAD segment on its own, one decoder_joint.run() per step in a Python loop
(onnx_asr/asr.py _AsrWithTransducerDecoding._decoding, onnx_asr/models/nemo.py _decode). On a GPU that is latency-
bound: the first pilot (Nov 27) measured the ASR step at ~29x realtime on an RTX 3090 while diarization ran ~580x.

What: the same greedy rule, applied to every segment of a VAD batch at once. Each loop step makes ONE decoder_joint
call for all segments still decoding (batch dim of the encoder frame, targets and LSTM states). Per segment the
decisions are exactly those of the reference loop: argmax token, argmax duration, state kept on blank, at most
max_tokens_per_step symbols per frame, t += duration (or 1 on blank / symbol limit). Only the batching differs.

install(): patch the class once, before the model is loaded. reference(): the original method, kept for tests.
"""
import numpy as np

_original = None


def _io_types(sess):
    return {i.name: i.type for i in sess.get_inputs()}


def _np_int(onnx_type):
    return np.int32 if onnx_type == "tensor(int32)" else np.int64


def batched_tdt_decoding(self, encoder_out, encoder_out_lens, /, **kwargs):
    from onnx_asr.utils import log_softmax            # same helper the reference uses for logprobs
    need_logprobs = kwargs.get("need_logprobs")
    if self.use_low_precision:
        encoder_out_lens = np.minimum(encoder_out_lens, encoder_out.shape[1])
    lens = np.asarray(encoder_out_lens, dtype=np.int64)
    B = encoder_out.shape[0]
    V, blank, max_sym = self._vocab_size, self._blank_idx, self._max_tokens_per_step
    types = getattr(self, "_ut_types", None)
    if types is None:
        types = self._ut_types = _io_types(self._decoder_joint)
    tgt_t, len_t = _np_int(types.get("targets")), _np_int(types.get("target_length"))

    s1, s2 = self._create_state()                     # (layers, 1, hidden)
    S1 = np.repeat(s1, B, axis=1)
    S2 = np.repeat(s2, B, axis=1)
    t = np.zeros(B, np.int64)
    emitted = np.zeros(B, np.int64)
    last = np.full(B, blank, np.int64)
    toks = [[] for _ in range(B)]
    stamps = [[] for _ in range(B)]
    lps = [[] for _ in range(B)]

    active = t < lens
    while active.any():
        idx = np.flatnonzero(active)
        n = len(idx)
        enc = np.ascontiguousarray(encoder_out[idx, t[idx], :][:, :, None], dtype=np.float32)   # (n, D, 1)
        out, o1, o2 = self._decoder_joint.run(
            ["outputs", "output_states_1", "output_states_2"],
            {"encoder_outputs": enc,
             "targets": last[idx].astype(tgt_t)[:, None],
             "target_length": np.ones(n, dtype=len_t),
             "input_states_1": np.ascontiguousarray(S1[:, idx, :]),
             "input_states_2": np.ascontiguousarray(S2[:, idx, :])})
        out = out.reshape(n, -1)
        logits = out[:, :V]
        tok = logits.argmax(axis=1)
        step = out[:, V:].argmax(axis=1)
        nb = tok != blank
        if nb.any():
            j = idx[nb]
            S1[:, j, :] = o1[:, nb, :]
            S2[:, j, :] = o2[:, nb, :]
            last[j] = tok[nb]
            emitted[j] += 1
            for k in np.flatnonzero(nb):
                b = idx[k]
                toks[b].append(int(tok[k]))
                stamps[b].append(int(t[b]))
                if need_logprobs:
                    lps[b].append(log_softmax(logits[k])[tok[k]])
        adv = np.where(step > 0, step, np.where(~nb | (emitted[idx] == max_sym), 1, 0))
        t[idx] += adv
        emitted[idx[adv > 0]] = 0
        active = t < lens

    for b in range(B):
        yield toks[b], stamps[b], (lps[b] if need_logprobs else None)


def install():
    """Use the batched decoder for every NemoConformerTdt model (Parakeet TDT)."""
    global _original
    from onnx_asr.models.nemo import NemoConformerTdt
    if _original is None:
        _original = NemoConformerTdt._decoding
        NemoConformerTdt._decoding = batched_tdt_decoding


def reference():
    """Back to onnx-asr's own per-segment loop (tests compare the two)."""
    from onnx_asr.models.nemo import NemoConformerTdt
    if _original is not None:
        NemoConformerTdt._decoding = _original
