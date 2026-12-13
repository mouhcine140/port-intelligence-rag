# Port Intelligence RAG

[![CI](https://github.com/mouhcine140/port-intelligence-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mouhcine140/port-intelligence-rag/actions/workflows/ci.yml)

Assistant documentaire local pour les activités portuaires. L'application répond en français à partir de PDF et TXT, avec des citations et une abstention lorsque les informations sont insuffisantes. L'inférence est locale ; Internet est nécessaire pour l'installation et le téléchargement initial des modèles.

## Résultats mesurés — 12 décembre 2026

MacBook Pro M1, 8 Go, Python 3.11, Qwen3 4B Instruct via Ollama. Corpus complet : 8 documents, 496 passages, empreintes SHA-256 vérifiées, aucune question ignorée.

| Indicateur | Régression (40) | Holdout (16) |
|---|---:|---:|
| Recall@1 (pages) | 81,25 % | 100 % |
| Recall@3 (pages) | 98,44 % | 100 % |
| Recall@6 (pages) | 100 % | 100 % |
| Recall du contexte | 100 % | 100 % |
| MRR@10 | 0,9115 | 1,0000 |
| Exactitude du contenu | 38/40 (95 %) | 15/16 (93,75 %) |
| Exactitude avec justification complète | 35/40 (87,5 %) | 15/16 (93,75 %) |
| Abstentions attendues respectées | 8/8 | 4/4 |
| Refus injustifiés | 1/32 | 1/12 |
| Réponses avec citations | 31/31 | 11/11 |
| Erreurs techniques | 0 | 0 |
| Latence moyenne totale | 8,80 s | 8,37 s |
| Latence médiane totale | 9,03 s | 7,88 s |
| Latence moyenne du retrieval | 0,72 s | 0,38 s |

44 tests passent en local, Ruff sans erreur. Les scores de contenu et de justification reposent sur une relecture assistée par IA, sans validation humaine indépendante. Les abstentions correctes sont incluses dans ces scores. Q10 est acceptée pour le contenu, mais pas pour la justification stricte. Le holdout a déjà été utilisé : il s'agit ici d'un contrôle de non-régression. Les latences sont celles de deux exécutions, sans protocole matériel contrôlé.

Détails : [résultats](docs/benchmark_results.json), [version à 402 chunks](docs/benchmark_results_402_chunks.json), [expériences antérieures](docs/benchmark_results_historical.json).

## Architecture

```mermaid
flowchart LR
    A[PDF / TXT] --> B[Extraction texte et tableaux]
    B --> C[Chunks 100 tokens / overlap 20]
    C --> D[MiniLM multilingue]
    C --> E[TF-IDF]
    Q[Question] --> R[Recherche hybride]
    D --> R
    E --> R
    R --> S{Pertinence suffisante ?}
    S -- non --> N[Abstention]
    S -- oui --> X[Top 6 et voisins]
    X --> L[Qwen3 4B via Ollama]
    L --> O[Réponse et citations]
```

| Fichier | Rôle |
|---|---|
| `src/document_loader.py` | PyMuPDF, texte et tableaux ; traitement sélectif des rapports financiers, reconstruction des lignes reconnues et extraction générique de repli |
| `src/chunker.py` | Découpage par phrases et fenêtres de tokens pour les phrases longues |
| `src/embeddings.py` | Embeddings multilingues normalisés, calcul local |
| `src/retrieval.py` | Index NumPy et TF-IDF en mémoire, recherche hybride et voisinage |
| `src/pipeline.py` | Indexation, construction du contexte, génération et citations |
| `src/providers/` | Interface du fournisseur LLM et client Ollama |
| `src/config.py` | Paramètres via variables d'environnement |
| `evaluation/` | Datasets, métriques, manifeste SHA-256 et script de benchmark |
| `app.py` | Interface Streamlit |

## Choix techniques

- J'utilise MiniLM multilingue (384 dimensions), avec des chunks de 100 tokens et un chevauchement de 20 pour limiter la troncature à l'encodage.
- La recherche combine 25 % de similarité sémantique et 75 % de TF-IDF. Les chunks de 20 tokens ou moins reçoivent un coefficient de 0,6.
- Je retiens six passages dont au moins un score individuel atteint 0,25, puis jusqu'à trois voisins sur la même page.
- Pour les PDF financiers, je conserve les blocs de texte et reconstruis un gabarit de comparaison à six colonnes. PyMuPDF extrait les autres tableaux, sauf sur les pages où ce gabarit est reconnu. Cette méthode reste dépendante de la mise en page.
- Qwen3 4B Instruct fonctionne via Ollama (contexte 4096, température 0, maximum 500 tokens en sortie). Pas de fine-tuning.
- L'index reste en mémoire : une base vectorielle externe n'est pas nécessaire pour ce corpus.

## Lancer le projet en local (méthode validée sur Mac)

Prérequis : Python 3.11, [Ollama](https://ollama.com/download) installé et démarré.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
ollama pull qwen3:4b-instruct
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
python -m streamlit run app.py
```

Ouvrir http://localhost:8501. **Load demo corpus** charge les PDF/TXT présents dans `data/documents/`. Pour tester uniquement Port Atlas, utiliser les trois fichiers fictifs fournis ou les importer via **Upload** puis **Build index**. Sur Apple Silicon, utiliser Ollama natif.

Exemples sur Port Atlas (corpus fictif) :

- Quelle est la capacité nominale annuelle du terminal Alpha ? → 850 000 EVP.
- Quelle est la fréquence de maintenance des portiques et leur objectif mensuel de disponibilité ? → 30 jours et 97 %, deux passages cités.
- Quel est le prix d'achat d'un portique ? → abstention attendue.

### Docker

#### Déploiement intégral

```bash
docker compose up --build
```

Compose démarre Streamlit et Ollama et télécharge automatiquement Qwen3.

La construction Linux ARM64, les 44 tests automatisés, le retrieval et le démarrage des services ont été validés.

Sur mon Mac M1 (8 Go de RAM), la génération sur CPU dépasse le timeout de 180 secondes.

#### Mode hybride (recommandé sur Apple Silicon)

Avec Ollama natif démarré :

```bash
ollama pull qwen3:4b-instruct
docker compose build app
docker compose run --rm --no-deps --service-ports \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  app
```

L'application est accessible sur http://localhost:8501.

Ce mode utilise Ollama natif avec l'accélération GPU Metal.

Tests réalisés sur Mac M1 :

| Question | Résultat | Temps total |
|---|---|---:|
| Capacité du terminal Alpha | 850 000 EVP, citation correcte | 27,54 s |
| Maintenance et disponibilité | 30 jours et 97 %, citations correctes | 12,05 s |
| Prix d'achat d'un portique | Abstention correcte | 3,94 s |

Les trois tests ont réussi. Les temps correspondent à une seule exécution par question.


## Évaluation reproductible

```bash
python -m evaluation.run --dataset demo
python -m evaluation.run --dataset demo --generate
python -m evaluation.run --dataset regression --generate
python -m evaluation.run --dataset holdout --generate
```

Les deux dernières commandes exigent le corpus complet d'origine dans `data/documents/` (ou le chemin fourni via `--documents`), avec contrôle des huit SHA-256 et du nombre de questions. Les cinq PDF Tanger Med ne sont pas redistribués ; voir [la provenance](docs/corpus_sources.md). Les trois documents fictifs de démonstration sont inclus. Les rapports JSON/Markdown et les extraits récupérés restent locaux et sont ignorés par Git.

| Dataset | Questions | Sans réponse | Documents |
|---|---:|---:|---:|
| demo | 34 | 8 | 3 fictifs |
| regression | 40 | 8 | 8 mixtes |
| holdout | 16 | 4 | 8 mixtes |

### Ablation — corpus complet après correction de l'extraction

| Variante | Recall@1 régression | Recall contexte régression | MRR@10 régression | Recall@1 holdout | Recall contexte holdout |
|---|---:|---:|---:|---:|---:|
| MiniLM seul | 71,88 % | 100 % | 0,839 | 66,67 % | 83,33 % |
| TF-IDF seul | 68,75 % | 65,63 % | 0,828 | 83,33 % | 83,33 % |
| Hybride | 68,75 % | 100 % | 0,841 | 91,67 % | 100 % |
| + pénalité | 81,25 % | 100 % | 0,911 | 100 % | 100 % |
| + voisins | 81,25 % | 100 % | 0,911 | 100 % | 100 % |

Le recall mesure la couverture des couples document/page attendus ; le MRR mesure le rang du premier résultat pertinent. La pénalité des chunks courts améliore le classement. L'ajout des voisins ne change pas ces métriques sur les deux jeux. Les 12 abstentions correctes proviennent du LLM, pas du seuil de retrieval.

### Profilage du retrieval

Sur 496 chunks, cinq questions répétées trois fois après préchauffage, sans génération ni indexation : médiane de 11,35 ms (4 threads), 10,02 ms (2 threads) et 9,52 ms (1 thread). En génération complète, le retrieval moyen atteint 0,72 s en régression et 0,38 s en holdout. Je conserve la configuration CPU actuelle ; ces mesures ne démontrent pas une accélération algorithmique.

Les diagnostics de nombres et de pages citées ne suffisent pas à valider le contenu d'une réponse.

## Tests et intégration continue

```bash
python -m pytest -q
```

Les tests couvrent l'extraction, le découpage, la recherche, les métriques et le pipeline. La CI exécute Ruff, pytest et le benchmark de retrieval sur les documents fictifs. Le commit `c5557f3` a passé la CI sur `main` le 12 décembre 2026. La génération Qwen3 sur le corpus complet et Docker ne sont pas testés par la CI.

## Limites et pistes d'amélioration

- PDF scannés sans OCR ; extraction des tableaux complexe et dépendante de leur structure.
- Le modèle peut refuser malgré une preuve pertinente (V06, H02), omettre une information (Q07) ou citer un passage insuffisant (Q16, V10). Il peut également transformer une possibilité en certitude (Q10). La couverture des pages n'est pas la couverture des affirmations.
- Contexte limité, sensibilité aux reformulations, absence de vérification sémantique automatique des citations et de garantie d'absence d'hallucinations.
- Prototype mono-utilisateur, sans historique de conversation fourni au LLM, sans authentification ni déploiement de production validé.
- Mesurer sur un corpus inédit et répéter les tests de latence dans des conditions contrôlées avant toute généralisation des résultats.

Projet de challenge technique CIRES Technologies, sans affiliation officielle à Tanger Med.
