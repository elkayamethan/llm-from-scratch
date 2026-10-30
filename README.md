# llm-from-scratch
> A learning project to familiarize myself with how LLMs work by building each component from scratch and training my own models.

## Scope
"From scratch" means building only on:
- Existing datasets.
- Fundamental PyTorch tensor operations and the basic building blocks (nn.Linear / nn.Embedding / nn.Parameter).
- PyTorch's autograd, autocast, torch.compile, and GPU kernels.
- PyTorch's AdamW optimizer.
- PyTorch's DDP and all-reduce.
- lm-eval as an evaluation harness.
- WebLLM for inference in the web demo.

The one higher-level concept I have not built myself, under the framework mentioned above, is the tokenizer, the LLMs built in this project use tiktoken's `gpt2` BPE.

## Models built
### ScratchLM / ScratchLM-Instruct
A 780M-parameter LLM (called `ScratchLM`) and an instruction variant (`ScratchLM-Instruct`).

The base model was pretrained on 30B tokens of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). The final pretraining checkpoint was then supervised fine-tuned on 3 epochs of [TuluTalk](https://huggingface.co/datasets/aladinDJ/tulutalk-annotated).

See [the full documentation](./documentation/ScratchLM.md) for every architectural component and training choice, the results and evaluations.

## Demos
### ScratchLM-Instruct
Chat with a 4-bit quantization of ScratchLM-Instruct in the browser on the [demo web app](https://elkayamethan.github.io/ScratchLM-web/).

The web app uses WebLLM for inference, with a KV cache and a temperature slider.
The model is downloaded straight into memory and nothing stays on the device after closing the tab.

**Note:** the web app requires WebGPU (and its shader-f16 feature), which are often available on modern hardware if 'Hardware acceleration' is enabled in the browser settings.

## AI usage
I used Claude Code for planning, debugging, launching small experiments, and writing **tests** to verify the code's correctness before allocating compute.
