"""Neuron Lab: a local web UI for steering Qwen3.5 neurons.

Run:  uv run app.py        then open http://127.0.0.1:7860 (opens automatically)
"""

import argparse
import json
import queue
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from engine import MODEL_ID, Engine, Neuron

ROOT = Path(__file__).parent
PRESETS = ROOT / "presets.json"

app = FastAPI()
engine: Engine


class NeuronIn(BaseModel):
    layer: int
    index: int
    dose: float = 1.0


class GenerateIn(BaseModel):
    prompt: str
    neurons: list[NeuronIn] = []
    mults: list[float] = [1.0, 0.0, -1.0]
    mode: str = "add"
    system: str = ""
    max_new_tokens: int = 300
    temperature: float = 0.7
    top_p: float = 0.8
    think: bool = False
    seed: int | None = None


class WordsIn(BaseModel):
    text: str
    layer_lo: int = 0
    layer_hi: int | None = None
    top: int = 25


class ExamplesIn(BaseModel):
    positive: list[str]
    negative: list[str]
    layer_lo: int = 0
    layer_hi: int | None = None
    top: int = 25


class PresetIn(BaseModel):
    name: str
    neurons: list[NeuronIn]
    note: str = ""


def _check(layer, index):
    if not (0 <= layer < engine.n_layers and 0 <= index < engine.n_neurons):
        raise HTTPException(400, f"layer must be 0-{engine.n_layers - 1}, neuron 0-{engine.n_neurons - 1}")


def _read_presets():
    return json.loads(PRESETS.read_text(encoding="utf-8")) if PRESETS.exists() else {}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/info")
def info():
    return {"model": engine.model_id, "layers": engine.n_layers, "neurons": engine.n_neurons}


@app.get("/api/neuron")
def neuron(layer: int, index: int):
    _check(layer, index)
    return engine.describe(layer, index)


@app.post("/api/generate")
def generate(req: GenerateIn):
    for n in req.neurons:
        _check(n.layer, n.index)
    engine.cancel.set()  # stop whatever is running; the new job waits for the GPU lock
    q = queue.Queue()

    def work():
        try:
            engine.generate(
                req.prompt, lambda col, text: q.put({"col": col, "text": text}),
                neurons=[Neuron(n.layer, n.index, n.dose) for n in req.neurons],
                mults=req.mults, mode=req.mode, system=req.system,
                max_new_tokens=req.max_new_tokens, temperature=req.temperature,
                top_p=req.top_p, think=req.think, seed=req.seed,
            )
        except Exception as e:
            q.put({"error": f"{type(e).__name__}: {e}"})
        finally:
            q.put(None)

    threading.Thread(target=work, daemon=True).start()

    def stream():
        while (item := q.get()) is not None:
            yield json.dumps(item) + "\n"
        yield json.dumps({"done": True}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/stop")
def stop():
    engine.cancel.set()
    return {"ok": True}


@app.post("/api/find/words")
def find_words(req: WordsIn):
    return engine.find_by_words(req.text, req.layer_lo, req.layer_hi, req.top)


@app.post("/api/find/examples")
def find_examples(req: ExamplesIn):
    if not req.positive or not req.negative:
        raise HTTPException(400, "need at least one positive and one negative example")
    return engine.find_by_examples(req.positive, req.negative, req.layer_lo, req.layer_hi, req.top)


@app.get("/api/presets")
def list_presets():
    return _read_presets()


@app.post("/api/presets")
def save_preset(req: PresetIn):
    presets = _read_presets()
    presets[req.name] = {"neurons": [n.model_dump() for n in req.neurons], "note": req.note}
    PRESETS.write_text(json.dumps(presets, indent=2, ensure_ascii=False), encoding="utf-8")
    return presets


@app.delete("/api/presets/{name}")
def delete_preset(name: str):
    presets = _read_presets()
    presets.pop(name, None)
    PRESETS.write_text(json.dumps(presets, indent=2, ensure_ascii=False), encoding="utf-8")
    return presets


def main():
    global engine
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    print(f"Loading {args.model} ...", flush=True)
    engine = Engine(args.model)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Neuron Lab ready at {url}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
