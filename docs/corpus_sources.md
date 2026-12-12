# Provenance du corpus

## Documents distribués pour la démonstration

Les trois fichiers suivants décrivent le Port Atlas fictif. Les chiffres, équipements et procédures sont synthétiques et ne doivent pas être attribués à Tanger Med :

- `01_operations_terminal.pdf`
- `04_maintenance.txt`
- `05_chaine_du_froid.pdf`

## Documents utilisés pour les évaluations locales

Cinq PDF Tanger Med fournis par le candidat ont complété le corpus de démonstration :

- `Communication_financiere_T3_2026-WEB.pdf`
- `Politique-Relation-Clients-.pdf`
- `Politique-de-Gestion-des-risques-.pdf`
- `Politique-environnementale-Generale-V1007.pdf`
- `Rapport-Financier-S1-2026.pdf`

Leur provenance exacte (URL de téléchargement) et les conditions de redistribution n'ont pas été confirmées. Ils restent exclus du dépôt par précaution, ainsi que les résultats détaillés contenant leurs extraits. Les obtenir auprès d'une source autorisée pour reproduire l'évaluation complète. Les empreintes SHA-256 du corpus testé figurent dans `docs/benchmark_results.json`, et chaque exécution de `python -m evaluation.run` enregistre celles du corpus utilisé.

Les documents fictifs et réels doivent rester clairement distingués. Les questions de référence et les résultats d'évaluation sont conservés hors du répertoire indexé `data/documents/`.
