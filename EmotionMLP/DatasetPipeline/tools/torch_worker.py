"""Single-device Transformers worker. Use backend_runtime.py for managed multi-device vLLM."""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--processor", choices=("CPU", "GPU", "TPU"), default="CPU")
parser.add_argument("--device-id", default="0", help="CUDA device ID; one independently managed worker per GPU")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8765)
args = parser.parse_args()

if args.processor == "TPU":
    raise SystemExit("This single-device Transformers helper does not implement distributed TorchTPU. Use backend_runtime.py with vLLM-TorchTPU; PyTorch/XLA is deprecated and is not used.")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if args.processor == "GPU":
    if not torch.cuda.is_available():
        raise SystemExit("GPU requested but PyTorch CUDA is unavailable; no CPU fallback is allowed")
    index = int(args.device_id)
    if index < 0 or index >= torch.cuda.device_count():
        raise SystemExit(f"CUDA device {index} is not visible; found {torch.cuda.device_count()} device(s)")
    props = torch.cuda.get_device_properties(index)
    if (props.major, props.minor) < (7, 5):
        raise SystemExit(f"CUDA device {index} compute capability {props.major}.{props.minor} is below the supported T4 minimum 7.5")
    device = torch.device(f"cuda:{index}")
    dtype = torch.float16
else:
    device = torch.device("cpu")
    dtype = torch.float32

tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False).to(device).eval()
status = {"processor": args.processor, "device": str(device), "device_id": args.device_id if args.processor == "GPU" else None,
          "device_name": torch.cuda.get_device_name(int(args.device_id)) if args.processor == "GPU" else "CPU",
          "dtype": str(dtype), "model": args.model, "initialized": True, "active": False, "request_count": 0}
lock = threading.Lock()
print(json.dumps({"event": "torch_worker_ready", **status}), flush=True)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *values): print(json.dumps({"event": "http", "message": fmt % values}), flush=True)
    def reply(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
    def do_GET(self):
        if self.path == "/health":
            with lock: snapshot = dict(status)
            self.reply(200, {"status": "ok", **snapshot})
        else: self.reply(404, {"error": "not found"})
    def do_POST(self):
        if self.path != "/v1/chat/completions": return self.reply(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            messages = req["messages"]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) if tokenizer.chat_template else "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
            batch = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                output = model.generate(**batch, max_new_tokens=int(req.get("max_tokens", 512)), do_sample=float(req.get("temperature", .4)) > 0,
                                        temperature=max(float(req.get("temperature", .4)), .01), top_p=float(req.get("top_p", .9)), pad_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(output[0][batch["input_ids"].shape[1]:], skip_special_tokens=True)
            if args.processor == "GPU": torch.cuda.synchronize(device)
            with lock: status["active"] = True; status["request_count"] += 1
            self.reply(200, {"id": "torch-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]})
        except Exception as exc: self.reply(500, {"error": f"inference failed on {device}: {type(exc).__name__}: {exc}"})

ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
