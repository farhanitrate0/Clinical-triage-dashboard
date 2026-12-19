"""Serve a base model, optionally with a LoRA adapter, on an OpenAI-style endpoint.

Needs: pip install torch transformers peft fastapi uvicorn
Run:  python hackathon/serve_local.py --base Qwen/Qwen3.5-2B [--adapter DIR] [--bare] [--port 8001]

- --adapter: folder with adapter_config.json and adapter_model.safetensors (the
  extracted Adaption download). Without it you serve the untuned base model.
- --bare: ignore the system message and send only the user's text. Use this for the
  tuned model, which was trained on text -> JSON with no instruction.
Then, for the eval:
  TRIAGE_BACKEND=local LOCAL_MODEL=x LOCAL_BASE_URL=http://localhost:8001/v1 \\
      python hackathon/eval/eval_extraction.py --name tuned
Greedy decoding, one request at a time. This is for evaluation, not production.
"""

import argparse
import threading

import torch
import uvicorn
from fastapi import FastAPI
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--base", required=True)
parser.add_argument("--adapter")
parser.add_argument("--bare", action="store_true")
parser.add_argument("--port", type=int, default=8001)
parser.add_argument("--max-new-tokens", type=int, default=220)
parser.add_argument(
    "--load-4bit",
    action="store_true",
    help="load the base in 4-bit (bitsandbytes NF4) so a 4B model fits in 6 GB",
)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.base)
if args.load_4bit:
    from transformers import BitsAndBytesConfig

    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": 0},
        use_kernels=False,  # hub kernels need triton, which Windows does not have
    )
else:
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).to(
        "cuda"
    )
if args.adapter:
    model = PeftModel.from_pretrained(model, args.adapter)
model.eval()
lock = threading.Lock()
app = FastAPI()


class Message(BaseModel):
    role: str
    content: str


class Request(BaseModel):
    messages: list[Message]
    model: str | None = None


def build_prompt(messages: list[Message]) -> str:
    chat = [m.model_dump() for m in messages]
    if args.bare:
        chat = [m for m in chat if m["role"] == "user"][-1:]
    try:
        return tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )


@app.post("/v1/chat/completions")
def complete(request: Request) -> dict:
    prompt = build_prompt(request.messages)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with lock, torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(
        output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    return {
        "id": "local",
        "object": "chat.completion",
        "model": request.model or args.base,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
