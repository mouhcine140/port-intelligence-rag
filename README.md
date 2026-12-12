# Port Intelligence RAG

Assistant documentaire local pour l'analyse de documents portuaires (PDF et TXT). Prototype réalisé dans le cadre d'un challenge technique CIRES Technologies ; il ne constitue pas un produit officiel de CIRES ou de Tanger Med.

## Fonctionnalités

- Import de plusieurs PDF textuels et fichiers TXT, ou chargement du corpus de démonstration.
- Recherche hybride sémantique et lexicale, puis génération d'une réponse en français.
- Citations associées aux documents et aux pages ; passages récupérés et latences consultables.
- Abstention lorsque l'information documentaire paraît insuffisante.
- Inférence locale via Ollama, sans clé API pour le pipeline principal.

## Architecture

```mermaid
flowchart TD
    A[PDF / TXT] --> B[Extraction et nettoyage]
    B --> C[Chunks 100 tokens / overlap 20]
    C --> D[MiniLM - embeddings 384D]
    C --> E[TF-IDF]
    Q[Question] --> R[Recherche hybride]
    D --> R
    E --> R
    R --> X[Expansion de contexte]
    X --> P[Prompt avec titre, source et page]
    P --> L[Qwen 3 4B Instruct / Ollama]
    L --> S[Streamlit : réponse et citations]
```

L'extraction préserve certains blocs des rapports financiers et reconstruit un format de tableau reconnu. Les autres documents utilisent l'extraction textuelle standard. Les embeddings sont normalisés ; le classement combine similarité sémantique (25 %) et TF-IDF (75 %), avec une pénalisation des passages très courts. Les six premiers passages admissibles peuvent être complétés par trois voisins au maximum. Le système utilise NumPy et scikit-learn, sans service de base vectorielle externe. L'index principal est construit en mémoire.

Le module `src/grounded.py` réunit la version retenue, partagée entre Streamlit et les évaluations finales. Le validateur JSON post-génération testé pendant le développement n'a pas été retenu. Les citations sont des références aux passages récupérés, pas une garantie de véracité.

## Installation

Prérequis : Python 3.11 (environnement de développement : macOS Apple Silicon M1, 8 Go de RAM), Ollama installé et espace disque suffisant pour les modèles. Télécharger Ollama depuis <https://ollama.com/download>.

Depuis le répertoire du projet :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
cp .env.example .env  # uniquement si .env n'existe pas déjà
ollama pull qwen3:4b-instruct
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
```

Démarrer Ollama (application ou `ollama serve` dans un autre terminal si le serveur n'est pas déjà actif). Le téléchargement initial des modèles et des dépendances nécessite Internet. Les inférences suivantes utilisent les modèles locaux par défaut. Les dépendances directes sont épinglées dans `requirements.txt`. Les versions transitives de l’ancien environnement sont conservées dans une sauvegarde locale hors dépôt. Une installation dans un environnement neuf reste à vérifier. Le moteur de génération final utilise uniquement Ollama ; aucune clé API cloud n’est requise.

```bash
python -m streamlit run app.py
```

Ouvrir <http://127.0.0.1:8501> puis utiliser **Load demo corpus** ou importer ses propres documents et cliquer sur **Build index**.

### Essayer le corpus fictif

- Combien de portiques de quai possède le terminal Alpha fictif du Port Atlas ? (6)
- Quelle est la fréquence de maintenance préventive des portiques du terminal Alpha ? (30 jours)
- Quelle est la capacité nominale annuelle du terminal Alpha ? (850 000 EVP)
- Quel est le prix d'achat exact d'un portique du terminal Alpha ? (information absente)

Les trois documents de démonstration Port Atlas sont synthétiques. Ils ne décrivent pas des installations réelles. Voir [provenance et corpus](docs/corpus_sources.md).

## Configuration retenue

| Paramètre | Valeur |
|---|---|
| LLM | `qwen3:4b-instruct` |
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Chunk / overlap | 100 / 20 tokens |
| Top-K / expansion | 6 / jusqu'à 3 voisins |
| Poids sémantique / lexical | 0,25 / 0,75 |
| Contexte LLM | 4096 tokens |
| Température / maximum de sortie | 0 / 500 tokens |

## Tests et résultats

```bash
python -m pytest -q
```

Avant le retrait du fournisseur cloud historique : 27 tests réussis, dont 3 spécifiques à ce fournisseur. La suite locale restante doit être relancée après ce nettoyage.

Évaluations du 12 décembre 2026 sur le corpus mixte complet (8 documents, 380 chunks) :

| Métrique | Régression (40) | Holdout (16) |
|---|---:|---:|
| Exactitude du contenu, abstentions appropriées incluses | 38/40 (95 %) | 15/16 (93,75 %) |
| Réponse entièrement justifiée ou abstention appropriée | 36/40 (90 %) | 15/16 (93,75 %) |
| Présence de citations parmi les réponses données | 31/31 | 11/11 |
| Abstentions appropriées | 8/8 | 4/4 |
| Refus injustifiés | 1/32 | 1/12 |
| Erreurs d'exécution | 0 | 0 |
| Latence moyenne | 9,64 s | 33,76 s |

Les scores de contenu et de justification proviennent d'une revue assistée par IA, non validée par un évaluateur humain indépendant. Le jeu de régression a servi pendant le développement ; le holdout est constitué de questions inédites sur les mêmes documents, pas d'un corpus externe. Le corpus réel n'est pas distribué ici par défaut. Le chargement des seuls documents fictifs ne reproduit donc pas les scores ci-dessus.

Les résultats agrégés sont dans `docs/benchmark_results.json`. Avec les huit fichiers originaux obtenus de manière autorisée, placés dans `data/documents/` sans autres PDF/TXT, les scripts suivants vérifient la configuration et les empreintes SHA-256 avant l'exécution :

```bash
python -m evaluation.regression_release
python -m evaluation.holdout_qwen3
```

Les références ne sont pas indexées et ne sont pas transmises au modèle lors de la génération. Les sorties détaillées, qui contiennent des passages du corpus, restent locales dans `evaluation/results/`. La notation de la qualité des réponses doit être refaite à chaque exécution. `regression_release.py` utilise les mêmes questions et paramètres que le test intégré, mais des références sans extraits copiés et un manifeste séparé.

## Limites et perspectives

- Les PDF scannés nécessitent un OCR non intégré. La reconstruction des tableaux est spécifique à un format reconnu, non universelle.
- Une citation valide syntaxiquement ne garantit pas que la réponse interprète correctement la preuve. Le test d'interface a notamment révélé une confusion entre une quantité ajoutée et un total ; une formulation explicite a permis d'obtenir la bonne réponse. Le changement de classement et celui de formulation n'ont pas été isolés.
- Le modèle peut s'abstenir malgré une preuve pertinente. Pas de validation sémantique automatique complète ni de garantie d'absence d'hallucinations.
- La latence dépend de la machine et du contexte. Le test holdout a notamment présenté un cas nettement plus lent.
- Prototype mono-utilisateur, sans authentification ni déploiement de production ; les questions sont traitées indépendamment, malgré l'historique affiché.
- Une extension raisonnable serait l'évaluation sur de nouveaux documents, une extraction PDF plus robuste et un contrôle sémantique des preuves.

## Organisation

```text
app.py                    Interface Streamlit
src/                      Chargement, chunking, embeddings, recherche et génération
src/grounded.py           Pipeline final partagé
src/providers/            Interface LLMProvider et implémentation Ollama
data/documents/            Corpus de démonstration fictif
data/index/                Emplacement des index générés (ignorés par Git)
evaluation/                Scripts finaux et références d'évaluation
tests/                     Tests unitaires
docs/                      Provenance et synthèse des performances
.env.example              Configuration locale sans secret
requirements.txt          Dépendances principales
```
