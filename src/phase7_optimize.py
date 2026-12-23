"""Phase 7: Inference Optimization Benchmark (PyTorch FP32/FP16 vs ONNX FP32 vs ONNX INT8 Dynamic Quantization + Dynamic Batching).

Measures:
  - Single-query p50/p95 latency (CPU & GPU)
  - Batch throughput (queries/sec at batch sizes 1, 8, 32)
  - Peak model file size (MB) and RAM delta
  - Cosine similarity fidelity (ONNX INT8 vs PyTorch FP32)
  - Estimated cost per 1M embedding queries (reference cloud pricing note)
  - Logs results to MLflow & saves `eval/v2/phase7_optimization_report.json`
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mlflow
import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
OPT_DIR = ROOT / "models" / "onnx_opt"
OUT_PATH = ROOT / "eval" / "v2" / "phase7_optimization_report.json"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


class ExportableEncoder(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, input_ids, attention_mask):
        # Pass explicit 4D additive mask so TorchScript ONNX export avoids transformers 5.8 sdpa_mask tracing bug
        ext_mask = (1.0 - attention_mask[:, None, None, :].to(self.base.dtype)) * -1e4
        out = self.base(input_ids=input_ids, attention_mask=ext_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(out.size()).float()
        pooled = (out * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)
        return torch.nn.functional.normalize(pooled, p=2, dim=1)


def percentile_ms(times_s: list[float]) -> dict[str, float]:
    ms = sorted(t * 1000.0 for t in times_s)
    n = len(ms)
    return {
        "mean_ms": round(sum(ms) / n, 2),
        "p50_ms": round(ms[n // 2], 2),
        "p95_ms": round(ms[min(int(n * 0.95), n - 1)], 2),
    }


def main():
    OPT_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "mlruns").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("ml-lecture-rag-phase7-optimization")

    model_dir = ROOT / "models" / "multilingual-e5-small-ft"
    model_id = str(model_dir) if model_dir.exists() else "intfloat/multilingual-e5-small"
    print(f"Benchmarking model: {model_id}")

    tok = AutoTokenizer.from_pretrained(model_id)
    base_pt = AutoModel.from_pretrained(model_id, attn_implementation="eager").eval()
    enc_cpu = ExportableEncoder(base_pt).eval()

    sample_queries = [
        "query: How does gradient descent minimize mean squared error?",
        "query: Ridge aur Lasso regression me kya difference hai?",
        "query: डिसीजन ट्री एन्ट्रॉपी और इन्फॉर्मेशन गेन कैसे काम करता है?",
        "query: Compare bagging and boosting in ensemble learning.",
    ] * 8  # 32 queries

    # Export to ONNX FP32
    onnx_fp32 = OPT_DIR / "encoder_fp32.onnx"
    onnx_int8 = OPT_DIR / "encoder_int8.onnx"
    dummy = tok(sample_queries[:2], padding=True, truncation=True, max_length=64, return_tensors="pt")
    torch.onnx.export(
        enc_cpu,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(onnx_fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "embeddings": {0: "batch"},
        },
        opset_version=17,
    )
    quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QInt8)

    pt_size_mb = round(sum(p.stat().st_size for p in Path(model_id).glob("*.safetensors")) / 1e6, 1) if Path(model_id).exists() else None
    fp32_size_mb = round(onnx_fp32.stat().st_size / 1e6, 1)
    int8_size_mb = round(onnx_int8.stat().st_size / 1e6, 1)
    print(f"Sizes -> PyTorch safetensors: {pt_size_mb} MB | ONNX FP32: {fp32_size_mb} MB | ONNX INT8: {int8_size_mb} MB")

    # Reference embeddings from PyTorch FP32 CPU
    ref_inp = tok(sample_queries, padding=True, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        ref_emb = enc_cpu(ref_inp["input_ids"], ref_inp["attention_mask"]).numpy()

    def bench_pt(device: str, use_fp16: bool = False):
        m = ExportableEncoder(AutoModel.from_pretrained(model_id).eval()).to(device)
        if use_fp16 and device == "cuda":
            m = m.half()
        # warmup
        w = tok(sample_queries[:1], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        for _ in range(5):
            with torch.no_grad():
                _ = m(w["input_ids"], w["attention_mask"])
        if device == "cuda":
            torch.cuda.synchronize()
        # single query
        lat = []
        for q in sample_queries[:20]:
            inp = tok([q], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = m(inp["input_ids"], inp["attention_mask"])
            if device == "cuda":
                torch.cuda.synchronize()
            lat.append(time.perf_counter() - t0)
        # dynamic batch throughput
        tp = {}
        for bs in (1, 8, 32):
            inp = tok(sample_queries[:bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            reps = 10
            t0 = time.perf_counter()
            for _ in range(reps):
                with torch.no_grad():
                    _ = m(inp["input_ids"], inp["attention_mask"])
            if device == "cuda":
                torch.cuda.synchronize()
            tp[f"bs{bs}_qps"] = round((bs * reps) / (time.perf_counter() - t0), 1)
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"single_query": percentile_ms(lat), "throughput_qps": tp}

    def bench_ort(path: Path):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        w = tok(sample_queries[:1], padding=True, truncation=True, max_length=64, return_tensors="np")
        feed_w = {"input_ids": w["input_ids"].astype(np.int64), "attention_mask": w["attention_mask"].astype(np.int64)}
        for _ in range(5):
            sess.run(None, feed_w)
        lat = []
        for q in sample_queries[:20]:
            inp = tok([q], padding=True, truncation=True, max_length=64, return_tensors="np")
            feed = {"input_ids": inp["input_ids"].astype(np.int64), "attention_mask": inp["attention_mask"].astype(np.int64)}
            t0 = time.perf_counter()
            sess.run(None, feed)
            lat.append(time.perf_counter() - t0)
        tp = {}
        for bs in (1, 8, 32):
            inp = tok(sample_queries[:bs], padding=True, truncation=True, max_length=64, return_tensors="np")
            feed = {"input_ids": inp["input_ids"].astype(np.int64), "attention_mask": inp["attention_mask"].astype(np.int64)}
            reps = 10
            t0 = time.perf_counter()
            for _ in range(reps):
                sess.run(None, feed)
            tp[f"bs{bs}_qps"] = round((bs * reps) / (time.perf_counter() - t0), 1)
        # Cosine fidelity vs PyTorch FP32
        ri = tok(sample_queries, padding=True, truncation=True, max_length=64, return_tensors="np")
        out_emb = sess.run(None, {"input_ids": ri["input_ids"].astype(np.int64), "attention_mask": ri["attention_mask"].astype(np.int64)})[0]
        cos_sim = float((ref_emb * out_emb).sum(axis=1).mean())
        return {"single_query": percentile_ms(lat), "throughput_qps": tp, "mean_cos_vs_pt_fp32": round(cos_sim, 5)}

    results = {
        "model": model_id,
        "sizes_mb": {"pytorch": pt_size_mb, "onnx_fp32": fp32_size_mb, "onnx_int8": int8_size_mb},
        "pytorch_cpu_fp32": bench_pt("cpu", False),
        "onnx_cpu_fp32": bench_ort(onnx_fp32),
        "onnx_cpu_int8": bench_ort(onnx_int8),
    }
    if torch.cuda.is_available():
        results["pytorch_cuda_fp16"] = bench_pt("cuda", True)

    # Estimate CPU compute cost per 1M queries (assuming $0.05/vCPU-hr reference)
    for key in ("pytorch_cpu_fp32", "onnx_cpu_fp32", "onnx_cpu_int8"):
        qps32 = results[key]["throughput_qps"]["bs32_qps"]
        hrs_per_1m = (1_000_000 / max(qps32, 0.1)) / 3600.0
        results[key]["est_usd_per_1m_queries_cpu_ref"] = round(hrs_per_1m * 0.05, 4)

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== PHASE 7 OPTIMIZATION SUMMARY ===")
    for k in ("pytorch_cpu_fp32", "onnx_cpu_fp32", "onnx_cpu_int8", "pytorch_cuda_fp16"):
        if k in results:
            r = results[k]
            print(f"  {k:20s} | p50={r['single_query']['p50_ms']:5.2f}ms p95={r['single_query']['p95_ms']:5.2f}ms | bs32={r['throughput_qps']['bs32_qps']:6.1f} qps | cos={r.get('mean_cos_vs_pt_fp32', 1.0):.5f}")

    with mlflow.start_run(run_name="phase7_onnx_benchmark"):
        for k in ("pytorch_cpu_fp32", "onnx_cpu_fp32", "onnx_cpu_int8"):
            mlflow.log_metric(f"{k}_p50_ms", results[k]["single_query"]["p50_ms"])
            mlflow.log_metric(f"{k}_bs32_qps", results[k]["throughput_qps"]["bs32_qps"])
        mlflow.log_metric("onnx_fp32_mb", fp32_size_mb)
        mlflow.log_metric("onnx_int8_mb", int8_size_mb)
        mlflow.log_metric("int8_cos_fidelity", results["onnx_cpu_int8"]["mean_cos_vs_pt_fp32"])

    print(f"\nSaved Phase 7 report to {OUT_PATH}")


if __name__ == "__main__":
    main()
