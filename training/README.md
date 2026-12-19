# Entraînement du réseau d'évaluation

Voir `IA-DEEP-LEARNING.md`. Le script n'a besoin que de numpy :

    python -I training/train.py DOSSIER_DES_DONNEES DOSSIER_DE_SORTIE

Dans GitHub Actions : workflow « AI dataset » (génère les parties), puis « AI train »
(entraîne et compare). Le modèle et le rapport sont dans l'artefact `ai-model`.
