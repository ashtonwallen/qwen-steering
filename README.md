# Neuron Lab

Compare three answers from Qwen3.5-4B for the same prompt. The middle column runs the base model. The side columns run with selected MLP neurons adjusted in opposite directions.

## Start the app

You need `uv` and an NVIDIA GPU with about 10 GB of VRAM. The first run downloads 8.9 GB of model weights to the Hugging Face cache.

```powershell
uv run app.py
```

On Windows, you can also open [`start.cmd`](start.cmd). The app opens at [127.0.0.1:7860](http://127.0.0.1:7860) after startup.

## Compare outputs

- **Neurons** lists the neurons to change and their signed doses. **Strength** scales every dose. The side columns use `+strength` and `−strength`.
- **Add** shifts the selected activations. **Set** clamps them to fixed values.
- **Inspector** uses the logit lens to show which tokens a neuron pushes up or down. Its description is an estimate.
- **Find neurons** takes a list of related words or two sets of example texts to compare.
- **Presets** can be saved or combined. They live in [`presets.json`](presets.json). Several examples, including the DJ, cat and Golden Gate Bridge, come from the [Qwen neuron zoo audit](https://github.com/martinbowling/qwen-neuron-audit).

Try a strength between 0.5 and 1.5. Above 2, the model often repeats itself. Changes in tone have been easiest to see in layers 10–18. Steering neurons in layers 20 and up tends to repeat a particular token. Compare a few search results one at a time to see which neuron has the effect you want.

## Activation scaling

For neuron *n* in layer *L*, add mode applies this offset at each token position.

    dose × median(‖residual after L‖) / ‖W_down[:, n]‖

The denominator is the norm of the neuron's output direction. The offset scales the residual-stream change to the layer's typical residual norm, measured on neutral text during startup. That makes a dose of 1 roughly comparable across layers.

The app uses PyTorch and Transformers to access the model activations directly.

- [`engine.py`](engine.py) loads and calibrates the model, runs generation and implements neuron inspection and search.
- [`app.py`](app.py) runs the FastAPI server and streams NDJSON.
- [`static/index.html`](static/index.html) contains the browser interface.

[MIT license](LICENSE)
