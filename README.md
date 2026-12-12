# Port Intelligence RAG

[![CI](https://github.com/mouhcine140/port-intelligence-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mouhcine140/port-intelligence-rag/actions/workflows/ci.yml)

Prototype d'assistant documentaire local pour les activités portuaires. Il répond en français à partir de PDF et TXT, affiche les passages cités avec leur document et leur page (si disponible), et tente de s'abstenir lorsque les documents ne suffisent pas. Aucun service d'IA cloud ni clé API ne sont nécessaires à l'inférence. Le téléchargement initial des modèles et dépendances nécessite Internet.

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

44 tests automatisés réussis (7 avertissements de dépréciation SWIG) ; Ruff sans erreur. Trois scénarios Streamlit avaient réussi sur le corpus fictif avant cette correction ; non rejoués depuis. Les résultats sémantiques proviennent d'une relecture assistée par IA, non d'une validation humaine indépendante. Les abstentions justifiées sont comptées comme correctes. La revue stricte de cette version compte aussi Q10 comme insuffisamment justifiée (modalité trop catégorique), sans pénaliser son « non » correct dans le score de contenu. Le Holdout, initialement distinct du jeu de réglage, a déjà été évalué sur l'ancienne version : cette exécution constitue un contrôle de non-régression, pas un nouveau test indépendant. Les latences correspondent à des exécutions uniques et ne constituent pas un benchmark matériel contrôlé.

Les résultats agrégés, le détail des variantes et les verdicts par question sont disponibles dans [docs/benchmark_results.json](docs/benchmark_results.json). Le benchmark précédent à 402 chunks est conservé dans [docs/benchmark_results_402_chunks.json](docs/benchmark_results_402_chunks.json) ; les expériences plus anciennes dans [docs/benchmark_results_historical.json](docs/benchmark_results_historical.json).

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

- MiniLM multilingue, vecteurs normalisés de 384 dimensions ; chunks de 100 tokens avec chevauchement de 20, pour limiter la troncature à l'encodage (128 tokens, titre et tokens spéciaux compris).
- Classement hybride : 25 % similarité sémantique, 75 % TF-IDF. Le lexical complète les embeddings sur les sigles, valeurs et noms propres, sans garantir une correspondance exacte.
- Pénalité de 0,6 pour les passages de 20 tokens ou moins. Sélection des six premiers passages admissibles (maximum des scores sémantique et lexical supérieur ou égal à 0,25), puis ajout de trois voisins au plus sur la même page. Le seuil porte sur les scores individuels, non le score hybride pondéré.
- Extraction financière spécialisée : conservation des blocs et reconstruction des montants et périodes pour un gabarit comparatif à six colonnes explicitement reconnu (années, périodes et montants lus dans le PDF). Les autres pages financières bénéficient de l'extraction générique PyMuPDF. Si un gabarit est reconnu sur une page, le fallback générique est désactivé pour cette page afin d'éviter une reconstruction ambiguë. Les autres tableaux d'une même page peuvent donc ne pas être structurés. Ce traitement ne couvre pas tous les tableaux ; un test sur un PDF synthétique inédit vérifie le fallback.
- Qwen3 4B Instruct, contexte de 4096 tokens, température 0, sortie limitée à 500 tokens. Aucun fine-tuning ; le modèle est guidé par les passages et les métadonnées.
- Index en mémoire : adapté à la taille du corpus, pas de serveur vectoriel externe nécessaire.

## Lancer le projet en local (méthode validée sur Mac)

Prérequis : Python 3.11, [Ollama](https://ollama.com/download) installé et démarré.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
ollama pull qwen3:4b-instruct
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
python -m streamlit run app.py
```

Ouvrir http://localhost:8501 et cliquer sur **Load demo corpus** (ou importer ses propres PDF/TXT). Sur Mac Apple Silicon, privilégier Ollama natif pour bénéficier de l'accélération disponible. Ne pas écraser un fichier `.env` existant lors d'une réinstallation.

Exemples sur Port Atlas (corpus fictif) :

- Quelle est la capacité nominale annuelle du terminal Alpha ? → 850 000 EVP.
- Quelle est la fréquence de maintenance des portiques et leur objectif mensuel de disponibilité ? → 30 jours et 97 %, deux passages cités.
- Quel est le prix d'achat d'un portique ? → abstention attendue.

### Docker (configuration fournie, non validée en exécution)

```bash
docker compose up --build
```

Le fichier Compose configure Streamlit sur localhost, Ollama et le téléchargement du modèle. Docker Desktop n'était pas installé sur la machine de validation ; la construction des images et leur démarrage restent à vérifier. Prévoir le téléchargement des modèles et suffisamment de mémoire.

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

Le Recall est calculé sur les couples document/page attendus et agrégé sur les questions avec réponse. Le MRR mesure le rang du premier résultat pertinent. L'expansion ne change pas les métriques de pages de ces deux jeux ; un bénéfice sur la génération n'est pas établi par cette ablation. Le seuil ne bloque aucune des 12 questions sans réponse avec la stratégie finale : leurs abstentions ont été produites par le LLM.

### Profilage du retrieval

Sur 496 chunks et cinq questions répétées trois fois après préchauffage, sans génération simultanée ni construction de l'index : médiane 11,35 ms à 4 threads CPU, 10,02 ms à 2 threads et 9,52 ms à 1 thread. Le temps moyen en génération complète est plus élevé (0,72 s / 0,38 s). Les écarts avec les anciens benchmarks peuvent refléter les conditions d'exécution ; aucune accélération algorithmique n'est revendiquée. Configuration des threads conservée.

Les diagnostics numériques et de couverture des pages citées ne mesurent pas l'exactitude sémantique. Ils peuvent notamment échouer sur les dates équivalentes ou les chiffres facultatifs. La relecture distingue contenu, exhaustivité et justification des affirmations.

## Tests et intégration continue

```bash
python -m pytest -q
```

Les tests couvrent le découpage, le classement, le filtrage et l'expansion, l'extraction financière, les métriques, le fournisseur Ollama et le pipeline. Les doubles de test évitent les appels LLM ; un test marqué `model` nécessite le modèle MiniLM local. Le workflow `.github/workflows/ci.yml` configure Ruff, pytest et l'évaluation du retrieval sur la démonstration ; la CI a réussi sur la version précédente de `main` (`18ef8cd`). Consulter le badge CI en haut de page pour le statut courant. Le workflow ne valide ni la génération Qwen3 sur le corpus complet ni Docker.

## Limites et pistes d'amélioration

- PDF scannés sans OCR ; extraction des tableaux complexe et dépendante de leur structure.
- Le modèle peut refuser malgré une preuve pertinente (V06, H02), omettre une information (Q07) ou citer un passage insuffisant (Q16, V10). Il peut également transformer une possibilité en certitude (Q10). La couverture des pages n'est pas la couverture des affirmations.
- Contexte limité, sensibilité aux reformulations, absence de vérification sémantique automatique des citations et de garantie d'absence d'hallucinations.
- Prototype mono-utilisateur, sans historique de conversation fourni au LLM, sans authentification ni déploiement de production validé.
- Mesurer sur un corpus inédit et répéter les tests de latence dans des conditions contrôlées avant toute généralisation des résultats.

Prototype réalisé pour un challenge technique CIRES Technologies ; ce n'est pas un produit officiel de CIRES ou de Tanger Med.
