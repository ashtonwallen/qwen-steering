"""Qwen3.5 neuron steering engine: calibration, steered generation, neuron inspection and search.

Steering recipe: for neuron n in layer L, add

    dose * median(||resid leaving layer L||, tokens 1:) / ||W_down[:, n]||

to that neuron's activation (the input to down_proj) at every token position, so the
residual stream moves by dose * (typical residual norm) along W_down[:, n].
"""

import re
import threading
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, StoppingCriteria
from transformers.generation.streamers import BaseStreamer

MODEL_ID = "Qwen/Qwen3.5-4B"

# Neutral text used only to measure typical residual-stream norms per layer.
CALIBRATION_TEXTS = [
    "The history of the printing press begins in the fifteenth century, when movable type "
    "made it possible to reproduce books far faster than scribes could copy them by hand.",
    "To make a simple tomato sauce, warm olive oil in a pan, add chopped garlic, and cook "
    "until fragrant before stirring in crushed tomatoes and a pinch of salt.",
    "Photosynthesis converts light energy into chemical energy. Plants absorb carbon dioxide "
    "and water, and with sunlight they produce glucose and release oxygen.",
    "The meeting has been moved to Thursday afternoon. Please bring the quarterly figures "
    "and any questions you have about the new scheduling system.",
    "In Python, a list comprehension builds a new list by applying an expression to each "
    "item of an iterable, optionally filtering items with a condition.",
    "The river winds through the valley for nearly forty miles before it reaches the coast, "
    "passing small farms, an old mill, and a stone bridge built in 1820.",
    "User: Can you recommend a good book for a long flight?\nAssistant: Sure! If you like "
    "mysteries, try a classic detective novel; it's easy to pick up and hard to put down.",
    "Regular exercise improves cardiovascular health, strengthens muscles, and has been "
    "linked to better sleep and lower stress for people of all ages.",
]


@dataclass
class Neuron:
    layer: int
    index: int
    dose: float

    def __str__(self):
        return f"L{self.layer} N{self.index} dose {self.dose:+g}"


class _Cancel(StoppingCriteria):
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


class _RowStreamer(BaseStreamer):
    """Streams each batch row's new text to emit(row, text_delta); emit(row, None) when a row ends."""

    def __init__(self, tok, rows, eos_ids, emit):
        self.tok, self.eos_ids, self.emit = tok, set(eos_ids), emit
        self.ids = [[] for _ in range(rows)]
        self.sent = [""] * rows
        self.done = [False] * rows
        self.saw_prompt = False

    def put(self, value):
        if not self.saw_prompt:  # generate() first passes the prompt ids
            self.saw_prompt = True
            return
        for r, toks in enumerate(value.view(len(self.ids), -1).tolist()):
            if self.done[r]:
                continue
            for t in toks:
                if t in self.eos_ids:
                    self.done[r] = True
                    break
                self.ids[r].append(t)
            self._flush(r, final=self.done[r])
            if self.done[r]:
                self.emit(r, None)

    def end(self):
        for r in range(len(self.ids)):
            if not self.done[r]:
                self._flush(r, final=True)
                self.emit(r, None)

    def _flush(self, r, final):
        text = self.tok.decode(self.ids[r], skip_special_tokens=True)
        if text.endswith("�") and not final:  # wait for the rest of a multi-byte char
            return
        if len(text) > len(self.sent[r]):
            self.emit(r, text[len(self.sent[r]):])
            self.sent[r] = text


class Engine:
    def __init__(self, model_id=MODEL_ID):
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        self.device = self.model.device
        lm = self.model.model.language_model
        self.layers = lm.layers
        self.n_layers = len(self.layers)
        self.n_neurons = self.layers[0].mlp.down_proj.in_features
        self.lock = threading.Lock()  # one GPU job at a time
        self.cancel = threading.Event()

        # The repo ships no generation_config, so the default eos misses <|im_end|>.
        self.eos_ids = sorted({self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id,
                               self.tok.pad_token_id} - {None})

        with torch.no_grad():
            self.resid_median = self._residual_medians()
            self.down_norms = torch.stack(
                [layer.mlp.down_proj.weight.float().norm(dim=0) for layer in self.layers]
            )  # (layers, neurons)

            # Logit lens: unembed(final_norm(v)) is proportional to E @ (g * v). Embeddings are tied.
            self.vocab = len(self.tok)
            self.E = self.model.get_input_embeddings().weight[: self.vocab]
            self.g_final = 1 + lm.norm.weight.float()
            # Mean and covariance of the gained unembedding rows, so a neuron's logit for a
            # token can be z-scored against its logits over the whole vocab in closed form.
            d = self.E.shape[1]
            mu = torch.zeros(d, device=self.device)
            cov = torch.zeros(d, d, device=self.device)
            for chunk in self.E.split(32768):
                c = chunk.float() * self.g_final
                mu += c.sum(0)
                cov += c.T @ c
            self.lens_mu = mu / self.vocab
            self.lens_cov = cov / self.vocab - torch.outer(self.lens_mu, self.lens_mu)

    # ---------- calibration ----------

    def _residual_medians(self):
        """Median norm of the residual stream leaving each layer, skipping token 0."""
        norms = defaultdict(list)

        def make_hook(L):
            def hook(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                norms[L].append(h[0, 1:].float().norm(dim=-1).cpu())
            return hook

        hooks = [layer.register_forward_hook(make_hook(L)) for L, layer in enumerate(self.layers)]
        try:
            for text in CALIBRATION_TEXTS:
                self.model(**self.tok(text, return_tensors="pt").to(self.device))
        finally:
            for h in hooks:
                h.remove()
        return [torch.cat(norms[L]).median().item() for L in range(self.n_layers)]

    def unit_scale(self, layer, index):
        """Activation added per unit of dose."""
        return self.resid_median[layer] / self.down_norms[layer, index].item()

    # ---------- steering ----------

    def _install_hooks(self, neurons, mults, mode):
        """Pre-hooks on down_proj; batch row b gets each neuron's dose times mults[b]."""
        by_layer = defaultdict(lambda: defaultdict(float))
        for n in neurons:
            by_layer[n.layer][n.index] += n.dose
        m = torch.tensor(mults, device=self.device, dtype=torch.float32)
        steered_rows = (m != 0)[:, None, None]
        hooks = []
        for L, doses in by_layer.items():
            idx = torch.tensor(list(doses), device=self.device)
            scale = torch.tensor([d * self.unit_scale(L, i) for i, d in doses.items()],
                                 device=self.device)
            amount = (m[:, None] * scale[None, :])[:, None, :]  # (rows, 1, k)

            def pre_hook(module, args, idx=idx, amount=amount):
                x = args[0].clone()
                cur = x[:, :, idx]
                amt = amount.to(x.dtype)
                if mode == "set":  # clamp the activation, but leave the 0x row untouched
                    x[:, :, idx] = torch.where(steered_rows, amt.expand_as(cur), cur)
                elif mode == "snip":  # ablate: zero the neuron in steered rows
                    x[:, :, idx] = torch.where(steered_rows, torch.zeros_like(cur), cur)
                else:
                    x[:, :, idx] = cur + amt
                return (x, *args[1:])

            hooks.append(self.layers[L].mlp.down_proj.register_forward_pre_hook(pre_hook))
        return hooks

    @torch.no_grad()
    def generate(self, prompt, emit, neurons=(), mults=(1.0, 0.0, -1.0), mode="add", system="",
                 max_new_tokens=300, temperature=0.7, top_p=0.8, think=False, seed=None):
        """Generate one reply per multiplier in a single batch, streaming emit(row, text)."""
        with self.lock:
            self.cancel.clear()
            messages = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": prompt}
            ]
            enc = self.tok.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=think,
                return_tensors="pt", return_dict=True,
            )
            rows = len(mults)
            input_ids = enc["input_ids"].repeat(rows, 1).to(self.device)
            if temperature > 0:
                sampling = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=20)
            else:
                sampling = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
            torch.manual_seed(seed if seed is not None else torch.seed())
            hooks = self._install_hooks(neurons, mults, mode)
            try:
                self.model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=max_new_tokens,
                    repetition_penalty=1.05,
                    eos_token_id=self.eos_ids,
                    pad_token_id=self.tok.pad_token_id,
                    streamer=_RowStreamer(self.tok, rows, self.eos_ids, emit),
                    stopping_criteria=[_Cancel(self.cancel)],
                    **sampling,
                )
            finally:
                for h in hooks:
                    h.remove()

    # ---------- inspection ----------

    def _token_strs(self, ids):
        return [self.tok.decode([i]) for i in ids]

    def _top_bottom(self, scores, k):
        top = scores.topk(k)
        bot = (-scores).topk(k)
        return {
            "pos": self._token_strs(top.indices.tolist()),
            "neg": self._token_strs(bot.indices.tolist()),
        }

    @torch.no_grad()
    def writes(self, layer, index, k=16):
        """Tokens the neuron's output direction pushes up (pos) and down (neg), via logit lens."""
        w = self.layers[layer].mlp.down_proj.weight[:, index].float()
        return self._top_bottom((self.E @ (w * self.g_final).to(self.E.dtype)).float(), k)

    @torch.no_grad()
    def reads(self, layer, index, k=16):
        """Rough guess at which tokens fire the neuron: its activation on each raw token embedding."""
        mlp = self.layers[layer].mlp
        ln = 1 + self.layers[layer].post_attention_layernorm.weight.float()
        gate = mlp.gate_proj.weight[index].float()
        up = mlp.up_proj.weight[index].float()
        acts = []
        for chunk in self.E.split(32768):
            x = chunk.float()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * ln
            acts.append(F.silu(x @ gate) * (x @ up))
        return self._top_bottom(torch.cat(acts), k)

    def describe(self, layer, index):
        # Weight-only math, so no lock: it can run while a generation is streaming.
        return {
            "layer": layer,
            "index": index,
            "unit_scale": self.unit_scale(layer, index),
            "resid_median": self.resid_median[layer],
            "writes": self.writes(layer, index),
            "reads": self.reads(layer, index),
        }

    # ---------- search ----------

    def _word_token_ids(self, words):
        """Single-token spellings of each word (with/without leading space, capitalized)."""
        ids, used = [], []
        for w in words:
            found = False
            for v in dict.fromkeys([w, " " + w, w.capitalize(), " " + w.capitalize(), w.lower(), " " + w.lower()]):
                t = self.tok.encode(v, add_special_tokens=False)
                if len(t) == 1 and t[0] not in ids:
                    ids.append(t[0])
                    used.append(v)
                    found = True
            if not found:  # fall back to the first token of " word"
                t = self.tok.encode(" " + w, add_special_tokens=False)[0]
                if t not in ids:
                    ids.append(t)
                    used.append(self.tok.decode([t]))
        return ids, used

    def _ranked(self, scores, layer_lo, top):
        """scores: (layers, neurons). Returns the top neurons by |score|, with a writes preview."""
        flat = scores.flatten()
        best = flat.abs().topk(min(top, flat.numel())).indices.tolist()
        out = []
        for i in best:
            L, n = divmod(i, self.n_neurons)
            L += layer_lo
            s = flat[i].item()
            w = self.writes(L, n, k=8)
            out.append({
                "layer": L, "index": n, "score": s, "dose": 1.0 if s > 0 else -1.0,
                "preview": w["pos"] if s > 0 else w["neg"],
            })
        return out

    @torch.no_grad()
    def find_by_words(self, text, layer_lo=0, layer_hi=None, top=25):
        """Neurons whose output direction most promotes (or suppresses) the given words."""
        layer_hi = self.n_layers - 1 if layer_hi is None else layer_hi
        words = [w for w in re.split(r"[,\n]+" if "," in text else r"\s+", text) if w.strip()]
        words = [w.strip() for w in words]
        ids, used = self._word_token_ids(words)
        target = (self.E[ids].float() * self.g_final).mean(0) - self.lens_mu
        rows = []
        for L in range(layer_lo, layer_hi + 1):
            W = self.layers[L].mlp.down_proj.weight.float()
            std = ((self.lens_cov @ W) * W).sum(0).clamp_min(1e-12).sqrt()
            rows.append((target @ W) / std)
        return {"tokens": used, "results": self._ranked(torch.stack(rows), layer_lo, top)}

    @torch.no_grad()
    def find_by_examples(self, positive, negative, layer_lo=0, layer_hi=None, top=25):
        """Neurons that fire more on the positive texts than the negative ones (z-scored)."""
        layer_hi = self.n_layers - 1 if layer_hi is None else layer_hi
        layer_ids = range(layer_lo, layer_hi + 1)

        def stats(texts):
            s = torch.zeros(len(layer_ids), self.n_neurons, device=self.device)
            s2 = torch.zeros_like(s)
            count = 0

            def make_hook(j):
                def hook(module, args):
                    a = args[0][0, 1:].float()
                    s[j] += a.sum(0)
                    s2[j] += a.pow(2).sum(0)
                return hook

            hooks = [self.layers[L].mlp.down_proj.register_forward_pre_hook(make_hook(j))
                     for j, L in enumerate(layer_ids)]
            try:
                for text in texts:
                    enc = self.tok(text, return_tensors="pt").to(self.device)
                    self.model(**enc)
                    count += enc["input_ids"].shape[1] - 1
            finally:
                for h in hooks:
                    h.remove()
            mean = s / max(count, 1)
            return mean, (s2 / max(count, 1) - mean.pow(2)).clamp_min(0)

        with self.lock:
            mp, vp = stats(positive)
            mn, vn = stats(negative)
            scores = (mp - mn) / ((vp + vn) / 2 + 1e-4).sqrt()
            return {"results": self._ranked(scores, layer_lo, top)}
