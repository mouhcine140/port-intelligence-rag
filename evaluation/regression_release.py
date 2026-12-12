"""Replay the known 40 regression questions on the integrated application pipeline."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from urllib.parse import urlparse

from src.config import (DOCUMENTS_DIR, TOP_K, SEMANTIC_WEIGHT, CHUNK_SIZE,
                        CHUNK_OVERLAP, EMBEDDING_MODEL, OLLAMA_MODEL,
                        OLLAMA_BASE_URL, OLLAMA_NUM_CTX, TEMPERATURE, MAX_OUTPUT_TOKENS)
from src.embeddings import EmbeddingModel
from src.grounded import build_grounded_index, create_grounded_pipeline


def main():
    out = Path("evaluation/results")
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads(Path("evaluation/regression_questions.json").read_text(encoding="utf-8"))
    baseline = json.loads(Path("evaluation/benchmark_manifest.json").read_text(encoding="utf-8"))
    paths = sorted(p for p in DOCUMENTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt"})
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    config = dict(generation_model=OLLAMA_MODEL, embedding_model=EMBEDDING_MODEL,
                  top_k=TOP_K, semantic_weight=SEMANTIC_WEIGHT, chunk_size=CHUNK_SIZE,
                  chunk_overlap=CHUNK_OVERLAP, num_ctx=OLLAMA_NUM_CTX,
                  temperature=TEMPERATURE, max_output_tokens=MAX_OUTPUT_TOKENS)
    expected_config = {**baseline["configuration"], "generation_model": "qwen3:4b-instruct"}
    if hashes != baseline["corpus_sha256"] or config != expected_config:
        raise SystemExit("Corpus or configuration differs from baseline (except the selected Qwen3 model).")
    if urlparse(OLLAMA_BASE_URL).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("Expected local Ollama.")
    if len(old) != 40 or len({r["id"] for r in old}) != 40:
        raise SystemExit("Expected 40 unique regression questions.")
    index = build_grounded_index(paths, EmbeddingModel())
    rag = create_grounded_pipeline(index)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = out / f"integrated_qwen3_regression_{stamp}.json"
    summary = out / f"integrated_qwen3_summary_{stamp}.json"
    records = []
    for i, r in enumerate(old, 1):
        record = {"id": r["id"], "question": r["question"], "reference": r["reference"], "error": None}
        try:
            record.update(rag.ask(r["question"]))
        except Exception as exc:
            record["error"] = str(exc)
        records.append(record)
        dest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{i}/40] {r['id']}: {record.get('answer', record['error'])}", flush=True)
    ok = [r for r in records if r["error"] is None]
    answered = [r for r in ok if not r["abstained"]]
    expected_abs = [r for r in ok if r["reference"]["expected_abstention"]]
    result = dict(dataset="regression_known_40", configuration=config, corpus_sha256=hashes,
                  indexed_chunks=len(index.chunks), completed=len(ok), errors=len(records)-len(ok),
                  answered=len(answered), citation_presence=sum(bool(r["sources"]) for r in answered),
                  justified_abstentions=sum(r["abstained"] for r in expected_abs),
                  false_abstentions=sum(r["abstained"] for r in ok if not r["reference"]["expected_abstention"]),
                  average_latency=mean(r["latency"] for r in ok) if ok else None,
                  manual_accuracy=None, note="Citation presence is not citation validity. Manual review required.")
    result["average_generation_time"] = mean(r["generation_time"] for r in ok) if ok else None
    result["average_retrieval_time"] = mean(r["retrieval_time"] for r in ok) if ok else None
    summary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2)); print(dest); print(summary)


if __name__ == "__main__":
    main()
