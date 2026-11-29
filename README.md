# Neuron Lab

A small local app for steering Qwen3.5-4B by turning individual MLP neurons up or down. You type one prompt and see three answers side by side: one with the neurons pushed up, one from the plain model, and one with them pushed down.

## Run

```powershell
uv run app.py      # or double-click start.cmd
```

It opens http://127.0.0.1:7860 after about 15 seconds. You need an NVIDIA GPU with about 10 GB of VRAM. The model weights (8.9 GB) download to your Hugging Face cache the first time.

## Usage

- **Neurons** is the list of neurons you're steering. Each has a dose, and its sign sets the direction.
- **Strength** scales every dose at once. The ▲ column runs at `+strength`, the middle column is the plain model, and ▼ runs at `−strength`.
- **add / set** chooses between adding to a neuron's activation and clamping it to a fixed value.
- **Inspector** shows which tokens a neuron pushes up or down (using the logit lens) and gives a rough guess at what makes it fire.
- **Find neurons** searches by words (`angry, furious, rage`) or by contrasting two sets of example texts.
- **Presets** lets you save neuron sets and stack them. They live in `presets.json`. The app comes with about 20, several of them taken from the [Qwen neuron zoo audit](https://github.com/martinbowling/qwen-neuron-audit), including a DJ, a cat and the Golden Gate Bridge.

## Tips

Strengths between 0.5 and 1.5 work best. Past 2, most neurons make the model fall into repeating itself.

Neurons that change the model's personality or mood tend to be in layers 10 to 18. Neurons in layer 20 and up mostly just make it repeat one word.

The finder's top hit often isn't the best one to steer with, so it's worth trying three or four candidates one at a time.

## Steering method

For neuron *n* in layer *L*, the app adds

    dose × median(‖residual after L‖) / ‖W_down[:, n]‖

to the neuron's activation at every position. That moves the residual stream by `dose` times its typical size along the neuron's output direction, so a dose of 1 means roughly the same thing in every layer. The medians are measured on neutral text when the app starts.

LM Studio and llama.cpp don't give access to the model's internals, so this uses PyTorch and transformers directly.

## Files

- `engine.py` loads the model and handles calibration, steered generation, the inspector and the finder
- `app.py` is the FastAPI server, which streams NDJSON
- `static/index.html` is the UI

MIT License.
