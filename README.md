# Port Intelligence RAG

[![CI](https://github.com/mouhcine140/port-intelligence-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mouhcine140/port-intelligence-rag/actions/workflows/ci.yml)

Assistant documentaire développé dans le cadre du challenge technique CIRES Technologies. Il permet de poser des questions en français sur des fichiers PDF et TXT, de consulter les sources utilisées et de signaler lorsqu'une information manque dans les documents.

Le modèle tourne en local avec Ollama, sans clé API. Une connexion Internet est nécessaire pour la première installation.

## Architecture

```mermaid
flowchart TD
    A[PDF / TXT] --> B[Extraction du texte et des tableaux]
    B --> C[Chunks : 100 tokens, overlap 20]
    C --> D[MiniLM multilingue]
    C --> E[TF-IDF]
    D --> R[Recherche hybride]
    E --> R
    Q[Question] --> R
    R --> S{Pertinence suffisante ?}
    S -- Non --> N[Abstention]
    S -- Oui --> X[Top 6 et voisins]
    X --> L[Qwen3 4B via Ollama]
    L --> O[Réponse avec citations ou abstention]
```

J'ai choisi une recherche hybride pour combiner la similarité sémantique (25 %) et la recherche par mots-clés (75 %). Une pénalité de 0,6 est appliquée aux passages de 20 tokens ou moins. Le contexte contient jusqu'à six passages et trois voisins, avec un seuil de pertinence de 0,25 sur les scores individuels.

L'index est stocké en mémoire avec NumPy et scikit-learn. Pour les tableaux financiers, j'ai ajouté un traitement spécifique au format de comparaison rencontré dans le rapport T3, avec une extraction générique de repli pour les formats non reconnus. Un VLM pourrait être utilisé pour traiter des tableaux plus complexes. Qwen3 utilise un contexte de 4096 tokens, une température de 0 et une sortie limitée à 500 tokens.

## Installation locale

Prérequis : Python 3.11 et [Ollama](https://ollama.com/download) installé et démarré.

```bash
git clone https://github.com/mouhcine140/port-intelligence-rag.git
cd port-intelligence-rag
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
ollama pull qwen3:4b-instruct
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
python -m streamlit run app.py
```

Ouvrir http://localhost:8501.

- **Load demo corpus** : charge les documents présents dans `data/documents/`.
- **Upload** puis **Build index** : permet d'utiliser ses propres documents.
- **Cited sources** : affiche les passages cités et les pages disponibles.
- **Technical details** : affiche les scores de recherche et les temps de traitement.

Exemples avec les trois documents fictifs fournis :

| Question | Réponse attendue |
|---|---|
| Quelle est la capacité annuelle du terminal Alpha ? | 850 000 EVP |
| Quelle est la fréquence de maintenance préventive et le taux de disponibilité cible ? | 30 jours et 97 % |
| Quel est le prix d'achat d'un portique ? | Information absente |

## Docker

### Déploiement intégral

```bash
docker compose up --build
```

La construction de l'image Linux ARM64, le démarrage des services, les 44 tests et le retrieval ont été vérifiés. Sur mon Mac M1 (8 Go de RAM), la génération sur CPU atteint le timeout de 180 secondes. La génération en Docker intégral n'a pas été validée sur une autre machine.

### Apple Silicon : mode hybride

Avec Docker Desktop et Ollama natif démarrés, arrêter les services Compose du projet s'ils sont déjà actifs :

```bash
docker compose stop
ollama pull qwen3:4b-instruct
docker compose build app
docker compose run --rm --no-deps --service-ports \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  app
```

Le RAG tourne dans Docker et Ollama utilise le GPU du Mac via Metal. Les trois questions de démonstration ont donné les résultats attendus, en 27,54 s, 12,05 s et 3,94 s respectivement (une exécution par question).

## Évaluation

Corpus complet : 8 documents, 496 passages indexés. Tests réalisés sur MacBook Pro M1, 8 Go de RAM.

| Métrique | Régression (40) | Holdout (16) |
|---|---:|---:|
| Recall@1 (pages) | 81,25 % | 100 % |
| Recall@3 (pages) | 98,44 % | 100 % |
| Recall@6 (pages) | 100 % | 100 % |
| MRR@10 | 0,9115 | 1,0000 |
| Abstentions attendues respectées | 8/8 | 4/4 |
| Refus injustifiés | 1/32 | 1/12 |
| Réponses avec citations | 31/31 | 11/11 |
| Latence moyenne totale | 8,80 s | 8,37 s |

Le recall est calculé sur les couples document/page attendus. La présence d'une citation ne garantit pas à elle seule la justesse d'une réponse. Les deux jeux ont déjà servi au développement ; ces résultats mesurent la non-régression, et les latences restent indicatives.

Les résultats détaillés, la méthode de notation des réponses et les comparaisons de variantes sont disponibles dans [docs/benchmark_results.json](docs/benchmark_results.json). Voir aussi les [résultats à 402 chunks](docs/benchmark_results_402_chunks.json) et les [expériences précédentes](docs/benchmark_results_historical.json).

Les 12 abstentions attendues proviennent du LLM. Le seuil de pertinence n'a déclenché aucune abstention sur ces 12 questions.

### Reproduire les tests

```bash
python -m evaluation.run --dataset demo
python -m evaluation.run --dataset demo --generate
python -m evaluation.run --dataset regression --generate
python -m evaluation.run --dataset holdout --generate
```

Le corpus de démonstration contient 3 documents fictifs et 34 questions. Les deux derniers benchmarks nécessitent les 8 fichiers d'origine (dans `data/documents/` ou via `--documents`). Leurs empreintes SHA-256 sont vérifiées. Les 5 PDF Tanger Med ne sont pas inclus dans le dépôt : voir [la provenance du corpus](docs/corpus_sources.md). Les rapports détaillés générés restent locaux.

## Structure du projet

| Fichier ou dossier | Rôle |
|---|---|
| `app.py` | Interface Streamlit |
| `src/document_loader.py` | Lecture des PDF/TXT et extraction des tableaux |
| `src/chunker.py` | Découpage des documents |
| `src/embeddings.py` | Encodage MiniLM |
| `src/retrieval.py` | Recherche hybride |
| `src/pipeline.py` | Indexation, contexte, génération et citations |
| `src/providers/` | Client Ollama et interface LLM |
| `src/config.py` | Configuration |
| `evaluation/` | Questions et scripts d'évaluation |
| `tests/` | Tests automatisés |

## Tests et CI

```bash
python -m pytest -q
```

44 tests passent en local et sous Docker. GitHub Actions exécute Ruff, pytest et le benchmark de retrieval sur le corpus fictif. La génération avec Qwen3 et les tests Docker ont été effectués séparément en local, pas dans la CI.

## Limites

- Pas d'OCR pour les PDF scannés ; extraction des tableaux dépendante de leur mise en page.
- Réponses parfois incomplètes, citations insuffisantes ou refus malgré une information disponible.
- Pas de vérification sémantique automatique des citations ni de garantie d'absence d'hallucinations.
- Prototype local mono-utilisateur, sans authentification ni mémoire conversationnelle côté LLM.
- Une évaluation sur un corpus inédit reste nécessaire.

Prototype réalisé pour le challenge CIRES Technologies, sans affiliation officielle à Tanger Med.
