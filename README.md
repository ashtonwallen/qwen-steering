# Neuron Lab

Push single MLP neurons in Qwen3.5-4B up or down. Same prompt, answered at
**+strength / 0 / −strength** side by side.

## Run

```powershell
uv run app.py      # or double-click start.cmd
```

Opens http://127.0.0.1:7860 after about 15 seconds. Needs an NVIDIA GPU with
about 10 GB of VRAM. Weights download to the Hugging Face cache (8.9 GB).

## Use

- **Neurons:** the active set, each with a dose. Sign sets direction.
- **Strength:** scales every dose. ▲ runs `+strength`, 0 the plain model,
  ▼ `−strength`.
- **add / set:** add pushes the activation. Set clamps it.
- **Inspector:** tokens a neuron pushes up or down (logit lens), and a rough
  guess at what makes it fire.
- **Find neurons:** by words (`angry, furious, rage`) or by contrasting two
  sets of example texts.
- **Presets:** save and stack neuron sets in `presets.json`. Ships with about
  20, several from the [Qwen neuron zoo audit](https://github.com/martinbowling/qwen-neuron-audit).

## What works

- Strength 0.5–1.5. Past 2, most neurons collapse into repetition.
- Layers 10–18 hold persona-level neurons. Layers 20+ mostly make the model
  repeat a word.
- The finder's top hit isn't always the best steer. Try 3–4 candidates one at
  a time.

## How it steers

For neuron *n* in layer *L*, add

    dose × median(‖residual after L‖) / ‖W_down[:, n]‖

to its activation at every position. The residual moves by `dose × typical
norm` along that neuron's output direction. Medians are measured at startup on
neutral text.

LM Studio and llama.cpp don't expose model internals, so this uses PyTorch and
transformers directly.

## Files

- `engine.py`: model, calibration, steered generation, inspector, finder
- `app.py`: FastAPI server, streams NDJSON
- `static/index.html`: UI

MIT License.
