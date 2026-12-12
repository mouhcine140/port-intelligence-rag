"""Evaluate new questions without modifying the integrated RAG."""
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


QUESTIONS = [{'id': 'H01', 'question': "Quel chiffre d'affaires cumulé TMPA annonce-t-elle à fin septembre 2026, et quelle est sa variation annuelle ?", 'reference': {'id': 'H01', 'question': "Quel chiffre d'affaires cumulé TMPA annonce-t-elle à fin septembre 2026, et quelle est sa variation annuelle ?", 'expected_answer': '3 673 MDhs, +9,3 %.', 'expected_sources': [{'source': 'Communication_financiere_T3_2026-WEB.pdf', 'page': 1}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H02', 'question': 'Quelles villes sont reliées par la solution ferroviaire intégrée annoncée avec le renforcement des services de Maersk ?', 'reference': {'id': 'H02', 'question': 'Quelles villes sont reliées par la solution ferroviaire intégrée annoncée avec le renforcement des services de Maersk ?', 'expected_answer': 'Tanger Med et Casablanca.', 'expected_sources': [{'source': 'Communication_financiere_T3_2026-WEB.pdf', 'page': 1}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H03', 'question': 'Par quels espaces maritimes passe désormais le service AE19/SE4 annoncé au T3 2026, et quel itinéraire remplace-t-il ?', 'reference': {'id': 'H03', 'question': 'Par quels espaces maritimes passe désormais le service AE19/SE4 annoncé au T3 2026, et quel itinéraire remplace-t-il ?', 'expected_answer': 'Mer Rouge et canal de Suez ; remplace le passage par le cap de Bonne-Espérance.', 'expected_sources': [{'source': 'Communication_financiere_T3_2026-WEB.pdf', 'page': 1}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H04', 'question': "Quels trois outils permettent le suivi régulier du niveau d'exposition aux risques du Groupe Tanger Med ?", 'reference': {'id': 'H04', 'question': "Quels trois outils permettent le suivi régulier du niveau d'exposition aux risques du Groupe Tanger Med ?", 'expected_answer': 'Indicateurs dédiés, cartographie des risques actualisée, système de reporting.', 'expected_sources': [{'source': 'Politique-de-Gestion-des-risques-.pdf', 'page': 4}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H05', 'question': 'À quelle date et par quelle fonction la politique de gestion des risques a-t-elle été approuvée ?', 'reference': {'id': 'H05', 'question': 'À quelle date et par quelle fonction la politique de gestion des risques a-t-elle été approuvée ?', 'expected_answer': '30 avril 2026, Président du Directoire.', 'expected_sources': [{'source': 'Politique-de-Gestion-des-risques-.pdf', 'page': 5}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H06', 'question': "Quelles caractéristiques doit avoir la communication avec les clients selon le principe de transparence et de qualité de l'information ?", 'reference': {'id': 'H06', 'question': "Quelles caractéristiques doit avoir la communication avec les clients selon le principe de transparence et de qualité de l'information ?", 'expected_answer': 'Claire, régulière et accessible, avec une information pertinente pour la gestion des opérations et activités.', 'expected_sources': [{'source': 'Politique-Relation-Clients-.pdf', 'page': 3}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H07', 'question': "Quel objectif sectoriel de l'OMI pour le transport maritime international est cité dans la politique environnementale, et à quel horizon ?", 'reference': {'id': 'H07', 'question': "Quel objectif sectoriel de l'OMI pour le transport maritime international est cité dans la politique environnementale, et à quel horizon ?", 'expected_answer': "Zéro émission à l'horizon 2050.", 'expected_sources': [{'source': 'Politique-environnementale-Generale-V1007.pdf', 'page': 3}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H08', 'question': "Comment les équipes de travail sont-elles organisées au terminal Alpha fictif : nombre d'équipes et durée d'un quart ?", 'reference': {'id': 'H08', 'question': "Comment les équipes de travail sont-elles organisées au terminal Alpha fictif : nombre d'équipes et durée d'un quart ?", 'expected_answer': 'Trois équipes de huit heures.', 'expected_sources': [{'source': '01_operations_terminal.pdf', 'page': 1}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H09', 'question': "Quelles trois catégories d'information figurent dans le dossier de fin de quart du terminal Alpha fictif ?", 'reference': {'id': 'H09', 'question': "Quelles trois catégories d'information figurent dans le dossier de fin de quart du terminal Alpha fictif ?", 'expected_answer': 'Mouvements réalisés, anomalies, opérations reportées.', 'expected_sources': [{'source': '01_operations_terminal.pdf', 'page': 1}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H10', 'question': "Que se passe-t-il lors de la réception d'un conteneur au Port Atlas fictif si son numéro ou sa destination présente une divergence ?", 'reference': {'id': 'H10', 'question': "Que se passe-t-il lors de la réception d'un conteneur au Port Atlas fictif si son numéro ou sa destination présente une divergence ?", 'expected_answer': "Mise en attente administrative jusqu'à clarification.", 'expected_sources': [{'source': '01_operations_terminal.pdf', 'page': 2}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H11', 'question': 'À quelle fréquence le stock de pièces de maintenance est-il revu au Port Atlas fictif ? Existe-t-il un seuil unique pour toutes les pièces ?', 'reference': {'id': 'H11', 'question': 'À quelle fréquence le stock de pièces de maintenance est-il revu au Port Atlas fictif ? Existe-t-il un seuil unique pour toutes les pièces ?', 'expected_answer': 'Chaque semaine ; non, aucun seuil unique.', 'expected_sources': [{'source': '04_maintenance.txt', 'page': None}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H12', 'question': 'Comment faut-il traiter une donnée manquante dans le tableau de suivi frigorifique du Port Atlas fictif ?', 'reference': {'id': 'H12', 'question': 'Comment faut-il traiter une donnée manquante dans le tableau de suivi frigorifique du Port Atlas fictif ?', 'expected_answer': 'La signaler comme manquante, sans la remplacer par une estimation silencieuse.', 'expected_sources': [{'source': '05_chaine_du_froid.pdf', 'page': 2}], 'expected_abstention': False, 'dataset': 'holdout'}}, {'id': 'H13', 'question': "Combien d'heures supplémentaires les équipes du terminal Alpha fictif ont-elles effectivement effectuées en novembre 2026 ?", 'reference': {'id': 'H13', 'question': "Combien d'heures supplémentaires les équipes du terminal Alpha fictif ont-elles effectivement effectuées en novembre 2026 ?", 'expected_answer': 'Information absente du corpus.', 'expected_sources': [], 'expected_abstention': True, 'dataset': 'holdout'}}, {'id': 'H14', 'question': 'Quelle marque et quel modèle exacts de capteurs de température équipent les conteneurs frigorifiques du Port Atlas fictif ?', 'reference': {'id': 'H14', 'question': 'Quelle marque et quel modèle exacts de capteurs de température équipent les conteneurs frigorifiques du Port Atlas fictif ?', 'expected_answer': 'Information absente du corpus.', 'expected_sources': [], 'expected_abstention': True, 'dataset': 'holdout'}}, {'id': 'H15', 'question': 'Quel jour précis a été inaugurée la solution ferroviaire intégrée Tanger Med-Casablanca mentionnée dans la communication T3 2026 ?', 'reference': {'id': 'H15', 'question': 'Quel jour précis a été inaugurée la solution ferroviaire intégrée Tanger Med-Casablanca mentionnée dans la communication T3 2026 ?', 'expected_answer': 'Information absente du corpus.', 'expected_sources': [], 'expected_abstention': True, 'dataset': 'holdout'}}, {'id': 'H16', 'question': "Quelle valeur numérique du niveau global d'exposition aux risques du Groupe Tanger Med est publiée pour octobre 2026 ?", 'reference': {'id': 'H16', 'question': "Quelle valeur numérique du niveau global d'exposition aux risques du Groupe Tanger Med est publiée pour octobre 2026 ?", 'expected_answer': 'Information absente du corpus.', 'expected_sources': [], 'expected_abstention': True, 'dataset': 'holdout'}}]
EXPECTED_CONFIG = {'generation_model': 'qwen3:4b-instruct', 'embedding_model': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', 'top_k': 6, 'semantic_weight': 0.25, 'chunk_size': 100, 'chunk_overlap': 20, 'num_ctx': 4096, 'temperature': 0.0, 'max_output_tokens': 500}
EXPECTED_HASHES = {'01_operations_terminal.pdf': 'fcb10eb3f1c3d32eec963966b5b193607d30cee57f3b19cdb72b3972b6a50cfd', '04_maintenance.txt': '6c46381b0e52529ae82421261ef37936f04db006d83c3c850fed4fa6dfa0d910', '05_chaine_du_froid.pdf': 'c0b52439f1cf845e5bbc442a2395e7ac00766e69d8f6183b07e4762c1d953c71', 'Communication_financiere_T3_2026-WEB.pdf': '2d7828b0241be8806c365b459f9b7c6eb26c32c5f153e9f7e9d9436cb947f4da', 'Politique-Relation-Clients-.pdf': 'daeff1a166ed994f6d5784a469b947a427db32ecc7ab6b3d4255141b7425c942', 'Politique-de-Gestion-des-risques-.pdf': '9bb77c44f0a6ecb611521d0ef7fea9a83e481af17e0b9050e4d42db048eb1268', 'Politique-environnementale-Generale-V1007.pdf': 'f475dbd0b9d59418971b42e0cca950eeb10468f6ed3f7131c04f5b98bbfe137d', 'Rapport-Financier-S1-2026.pdf': 'a67232305f013a04586676f334c2f3aff634a00b7c1d642fcc5d177e7ed086a3'}


def main():
    out = Path("evaluation/results")
    out.mkdir(parents=True, exist_ok=True)
    old = QUESTIONS
    paths = sorted(p for p in DOCUMENTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt"})
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    config = dict(generation_model=OLLAMA_MODEL, embedding_model=EMBEDDING_MODEL,
                  top_k=TOP_K, semantic_weight=SEMANTIC_WEIGHT, chunk_size=CHUNK_SIZE,
                  chunk_overlap=CHUNK_OVERLAP, num_ctx=OLLAMA_NUM_CTX,
                  temperature=TEMPERATURE, max_output_tokens=MAX_OUTPUT_TOKENS)
    expected_config = EXPECTED_CONFIG
    if hashes != EXPECTED_HASHES or config != expected_config:
        raise SystemExit("Corpus or configuration differs from baseline (except the selected Qwen3 model).")
    if urlparse(OLLAMA_BASE_URL).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("Expected local Ollama.")
    if len(old) != 16 or len({r["id"] for r in old}) != 16:
        raise SystemExit("Expected 16 unique holdout questions.")
    index = build_grounded_index(paths, EmbeddingModel())
    rag = create_grounded_pipeline(index)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = out / f"holdout_qwen3_results_{stamp}.json"
    summary = out / f"holdout_qwen3_summary_{stamp}.json"
    records = []
    for i, r in enumerate(old, 1):
        record = {"id": r["id"], "question": r["question"], "reference": r["reference"], "error": None}
        try:
            record.update(rag.ask(r["question"]))
        except Exception as exc:
            record["error"] = str(exc)
        records.append(record)
        dest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{i}/16] {r['id']}: {record.get('answer', record['error'])}", flush=True)
    ok = [r for r in records if r["error"] is None]
    answered = [r for r in ok if not r["abstained"]]
    expected_abs = [r for r in ok if r["reference"]["expected_abstention"]]
    result = dict(dataset="holdout_new_16", configuration=config, corpus_sha256=hashes,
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
