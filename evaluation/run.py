"""Reproducible evaluation of the RAG pipeline.

Retrieval (no LLM needed, a few seconds):
    python -m evaluation.run                      # public demo corpus, 34 questions
    python -m evaluation.run --dataset regression # needs the 8 documents in data/documents

Retrieval + answers (needs Ollama running):
    python -m evaluation.run --generate

For every question with expected sources, the retrieval part compares the
(document, page) pairs returned by each retriever variant with the expected
ones. It prints an ablation table and writes a JSON + Markdown report to
evaluation/results/.
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from evaluation.metrics import (
    average,
    chunk_key,
    citation_coverage,
    expected_set,
    numbers_in,
    numbers_match,
    recall_at_k,
    reciprocal_rank,
)
from src import config
from src.pipeline import RAGPipeline, build_index
from src.retrieval import HybridRetriever

EVAL_DIR = Path(__file__).resolve().parent
DATASETS_DIR = EVAL_DIR / "datasets"
RESULTS_DIR = EVAL_DIR / "results"
MANIFEST = EVAL_DIR / "benchmark_manifest.json"

# Each variant adds one component to the previous one.
VARIANTS = {
    "Sémantique seule (MiniLM)": dict(mode="semantic", expand_neighbors=False,
                                      penalize_short_chunks=False),
    "Lexicale seule (TF-IDF)": dict(mode="lexical", expand_neighbors=False,
                                    penalize_short_chunks=False),
    "Hybride 0,25 / 0,75": dict(mode="hybrid", expand_neighbors=False,
                                penalize_short_chunks=False),
    "+ pénalité chunks courts": dict(mode="hybrid", expand_neighbors=False,
                                     penalize_short_chunks=True),
    "+ voisins (version finale)": dict(mode="hybrid", expand_neighbors=True,
                                       penalize_short_chunks=True),
}
FINAL_VARIANT = "+ voisins (version finale)"


def load_questions(dataset: str, available: set[str]) -> tuple[list[dict], list[str]]:
    """Questions whose expected documents are all in the corpus, and the skipped ids."""
    path = Path(dataset)
    if not path.is_file():
        path = DATASETS_DIR / f"{dataset}.json"
    questions = json.loads(path.read_text(encoding="utf-8"))

    kept, skipped = [], []
    for question in questions:
        sources = {s["source"] for s in question["expected_sources"]}
        (kept if sources <= available else skipped).append(question)
    return kept, [q["id"] for q in skipped]


def evaluate_retrieval(index, questions: list[dict], top_k: int) -> dict:
    answerable = [q for q in questions if q["expected_sources"]]
    unanswerable = [q for q in questions if q["expected_abstention"]]
    report = {}

    for name, options in VARIANTS.items():
        retriever = HybridRetriever(index, **options)
        r1, r3, rk, rctx, rr = [], [], [], [], []

        for question in answerable:
            relevant = expected_set(question)
            ranked = [chunk_key(index.chunks[i]) for i in retriever.rank(question["question"])]
            context = [chunk_key(r["chunk"]) for r in retriever.retrieve(question["question"], top_k)]
            r1.append(recall_at_k(ranked, relevant, 1))
            r3.append(recall_at_k(ranked, relevant, 3))
            rk.append(recall_at_k(ranked, relevant, top_k))
            rctx.append(recall_at_k(context, relevant, len(context)) if context else 0.0)
            rr.append(reciprocal_rank(ranked, relevant))

        blocked = sum(not retriever.retrieve(q["question"], top_k) for q in unanswerable)
        report[name] = {
            "recall@1": average(r1),
            "recall@3": average(r3),
            f"recall@{top_k}": average(rk),
            "recall_contexte": average(rctx),
            "mrr@10": average(rr),
            "abstentions_avant_llm": f"{blocked}/{len(unanswerable)}",
        }

    return report


def verify_benchmark(dataset: str, corpus: dict, question_count: int, skipped: list) -> None:
    """Named full benchmarks must use the original eight documents, without skips."""
    if dataset not in {"regression", "holdout"}:
        return
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if corpus != manifest["corpus_sha256"]:
        raise ValueError("Full benchmark requires the original 8 documents (SHA-256 mismatch).")
    if skipped or question_count != manifest["question_counts"][dataset]:
        raise ValueError("Incomplete benchmark questions.")


def evaluate_answers(index, questions: list[dict], top_k: int, checkpoint=None) -> tuple[dict, list[dict]]:
    from src.providers.ollama import OllamaProvider

    pipeline = RAGPipeline(HybridRetriever(index, **VARIANTS[FINAL_VARIANT]),
                           OllamaProvider(), top_k=top_k)
    records = []

    for n, question in enumerate(questions, start=1):
        record = {"id": question["id"], "question": question["question"], "reference": question,
                  "expected_answer": question["expected_answer"],
                  "expected_abstention": question["expected_abstention"], "error": None}
        try:
            result = pipeline.ask(question["question"])
            record.update(result)
            coverage = citation_coverage(question, result["sources"])
            record.update({
                "citation_presence": bool(result["sources"]),
                "expected_page_coverage": coverage,
                "all_expected_pages_cited": coverage == 1.0 if coverage is not None else None,
                "reference_numeric_coverage": numbers_match(question["expected_answer"], result["answer"]),
                "extra_numeric_strings": sorted(set(numbers_in(result["answer"]))
                                                - set(numbers_in(question["expected_answer"]))),
                "manual_correctness": None,
                "manual_citation_support": None,
            })
        except Exception as exc:
            record.update(error=f"{type(exc).__name__}: {exc}", answer=None, abstained=None,
                          sources=[], retrieved_sources=[], latency=None)
        records.append(record)
        if checkpoint is not None:
            checkpoint(records)
        print(f"[{n}/{len(questions)}] {question['id']}: "
              f"{str(record['error'] or record['answer'])[:100]}", flush=True)

    successful = [r for r in records if not r["error"]]
    answerable = [r for r in records if not r["expected_abstention"]]
    unanswerable = [r for r in records if r["expected_abstention"]]
    answered = [r for r in successful if not r["abstained"]]
    numeric = [r for r in answered if not r["expected_abstention"]
               and r["reference_numeric_coverage"] is not None]
    relevant_answers = [r for r in answered if r["expected_page_coverage"] is not None]
    summary = {
        "questions": len(records),
        "errors": len(records) - len(successful),
        "answered": len(answered),
        "abstentions_correctes": f"{sum(r['abstained'] is True for r in unanswerable)}/{len(unanswerable)}",
        "refus_injustifies": f"{sum(r['abstained'] is True for r in answerable)}/{len(answerable)}",
        "presence_citations": f"{sum(r['citation_presence'] for r in answered)}/{len(answered)}",
        "couverture_numerique_reference": f"{sum(r['reference_numeric_coverage'] for r in numeric)}/{len(numeric)}",
        "couverture_pages_attendues": average(r["expected_page_coverage"] for r in relevant_answers),
        "toutes_pages_attendues_citees": f"{sum(r['all_expected_pages_cited'] for r in relevant_answers)}/{len(relevant_answers)}",
        "latence_moyenne_s": average(r["latency"] for r in successful),
        "generation_moyenne_s": average(r["generation_time"] for r in successful),
        "retrieval_moyenne_s": average(r["retrieval_time"] for r in successful),
        "manual_accuracy": None,
        "manual_supported_accuracy": None,
        "note": "Automatic diagnostics only; semantic correctness and citation support require review.",
    }
    return summary, records


def markdown_table(report: dict, top_k: int) -> str:
    columns = ["recall@1", "recall@3", f"recall@{top_k}", "recall_contexte", "mrr@10"]
    header = ["Variante", "Recall@1", "Recall@3", f"Recall@{top_k}",
              "Recall contexte", "MRR@10", "Abstention avant LLM"]
    lines = ["| " + " | ".join(header) + " |",
             "|---|" + "---:|" * (len(header) - 1)]
    for name, values in report.items():
        cells = [f"{values[c]:.2f}" for c in columns] + [values["abstentions_avant_llm"]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="demo",
                        help="demo, regression, holdout, or a path to a JSON file")
    parser.add_argument("--documents", type=Path, default=config.DOCUMENTS_DIR)
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--generate", action="store_true",
                        help="also generate answers with Ollama (slow)")
    args = parser.parse_args(argv)

    paths = sorted(p for p in args.documents.iterdir()
                   if p.is_file() and p.suffix.lower() in {".pdf", ".txt"})
    questions, skipped = load_questions(args.dataset, {p.name for p in paths})
    corpus = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    verify_benchmark(args.dataset, corpus, len(questions), skipped)
    if not questions:
        raise SystemExit("No question matches the documents found.")

    from src.embeddings import EmbeddingModel

    index = build_index(paths, EmbeddingModel())
    print(f"{len(paths)} documents, {len(index.chunks)} chunks, "
          f"{len(questions)} questions ({len(skipped)} skipped: documents missing)\n")

    retrieval = evaluate_retrieval(index, questions, args.top_k)
    table = markdown_table(retrieval, args.top_k)
    print(table)

    report = {
        "dataset": args.dataset,
        "date": datetime.now().isoformat(timespec="seconds"),
        "configuration": {
            "embedding_model": config.EMBEDDING_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "extract_tables": config.EXTRACT_TABLES,
            "top_k": args.top_k,
            "semantic_weight": config.SEMANTIC_WEIGHT,
            "min_score": config.MIN_SCORE,
        },
        "corpus_sha256": corpus,
        "chunks": len(index.chunks),
        "questions": len(questions),
        "skipped_questions": skipped,
        "retrieval": retrieval,
    }
    markdown = [f"# Évaluation `{args.dataset}` — {report['date']}", "",
                f"{len(paths)} documents, {len(index.chunks)} chunks, {len(questions)} questions.",
                "", "## Retrieval", "", table]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = RESULTS_DIR / f"{Path(args.dataset).stem}_{stamp}"

    if args.generate:
        print(f"\nGénération avec {config.OLLAMA_MODEL}...")
        report["configuration"].update(
            generation_model=config.OLLAMA_MODEL, num_ctx=config.OLLAMA_NUM_CTX,
            temperature=config.TEMPERATURE, max_output_tokens=config.MAX_OUTPUT_TOKENS,
        )
        partial = base.with_suffix(".partial.json")

        def checkpoint(records):
            temp = partial.with_suffix(".tmp")
            temp.write_text(json.dumps({**report, "records": records, "complete": False},
                                       ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(partial)

        summary, records = evaluate_answers(index, questions, args.top_k, checkpoint=checkpoint)
        report["answers"] = summary
        report["records"] = records
        markdown += ["", "## Réponses (version finale)", ""]
        markdown += [f"- **{key.replace('_', ' ')} :** {value}" for key, value in summary.items()]
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        report["complete"] = True

    base.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    base.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    if args.generate:
        partial.unlink(missing_ok=True)
    print(f"\nRapport : {base.with_suffix('.md')}")
    if args.generate and report["answers"]["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
