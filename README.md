# Construction Ergonomic Assessment

A Gradio web app for assessing construction postures from a worksite image. YOLOv8 Pose estimates body keypoints, the rule evaluator calculates baseline scores and retrieves ErgoKG evidence, and Qwen3-VL generates a four-section assessment report. The dashboard also reports language entropy and evidence gaps.

# Visualization interface
<img width="2150" height="1858" alt="屏幕截图 2026-12-13 151211" src="https://github.com/user-attachments/assets/39caa89f-efa7-411c-a0c0-a1002e9c632c" />

## Requirements

- Python 3.10 on Linux
- An NVIDIA GPU, a CUDA-compatible driver, and sufficient GPU memory for the 8B vision-language model
- Local Qwen3-VL base weights, YOLOv8 Pose weights, and a compatible PEFT LoRA adapter

## Install

Run these commands from the repository root. This configuration uses the CUDA 12.1 builds of PyTorch and torchvision.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## Download and configure model weights

Download the public base and pose weights before starting the app. The server loads model files locally.

```bash
mkdir -p models
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir models/Qwen3-VL-8B-Instruct
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8l-pose.pt -o models/yolov8l-pose.pt
```

Obtain the project’s fine-tuned LoRA adapter from its owner or supply your own compatible PEFT adapter trained against `Qwen/Qwen3-VL-8B-Instruct`. Put `adapter_config.json` and `adapter_model.safetensors` in `models/ergo-lora/`. The Hugging Face base-model download does not include this adapter. The project-specific adapter is distributed separately, and this repository does not publish a download location for it.

| Model file or directory | Default location | Environment variable |
| --- | --- | --- |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | `models/Qwen3-VL-8B-Instruct/` | `ERGO_BASE_MODEL` |
| PEFT LoRA adapter | `models/ergo-lora/` | `ERGO_LORA_ADAPTER` |
| [YOLOv8l Pose](https://docs.ultralytics.com/tasks/pose/) | `models/yolov8l-pose.pt` | `ERGO_POSE_WEIGHTS` |

If your weights are stored elsewhere, export the corresponding environment variables with their absolute local paths before starting the server.

## Deploy

```bash
python serve.py ours --port 7870
```

Open `http://127.0.0.1:7870/` on the server. For a remote server, forward port `7870` using VS Code Remote SSH or run this command on your local machine and keep the connection open.

```bash
ssh -N -L 17870:127.0.0.1:7870 YOUR_USER@YOUR_SERVER
```

With this tunnel, open `http://127.0.0.1:17870/` on your local machine. The app creates `ours/` for uploads and local assessment JSON files.
<img width="2150" height="1858" alt="屏幕截图 2026-12-13 151211" src="https://github.com/user-attachments/assets/bcaa0fdf-599b-4520-a64a-5ea28a8c6e57" />


## Repository contents

- `app/` contains the dashboard, scoring, inference, prompt, and entropy code.
- `kg/` contains the ErgoKG rules and ontology loaded by the evaluator.
- `entropy_data/tfidf_model.json` contains the fixed vocabulary and IDF coefficients required for entity entropy. It contains no image dataset or model checkpoint.
- `serve.py` and `requirements.txt` provide the entry point and dependencies.
