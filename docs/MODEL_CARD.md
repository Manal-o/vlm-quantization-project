# Fiche modèle

| | SmolVLM-Instruct | Qwen2-VL-2B-Instruct |
|---|---|---|
| Identifiant HF | HuggingFaceTB/SmolVLM-Instruct | Qwen/Qwen2-VL-2B-Instruct |
| Paramètres | ~2 milliards | ~2 milliards |
| Licence | à confirmer sur la page du modèle (Apache 2.0 d'après nos souvenirs) | à confirmer sur la page du modèle (Apache 2.0 d'après nos souvenirs) |
| Usage prévu | légender ou décrire des images | légender ou décrire des images |
| Précisions testées | fp16, 8 bits (LLM.int8), 4 bits (NF4) | fp16, 8 bits (LLM.int8), 4 bits (NF4) |

## Résultats (200 images, Tesla T4)
Voir `results/tables/summary.csv`. Résumé : en 4 bits, la taille est divisée par 3, la latence augmente (1,4 à 2,4 fois), la qualité de SmolVLM baisse légèrement (CIDEr -8 %), celle de Qwen2-VL monte (probablement à cause de légendes plus courtes).

## Limites
Légendes parfois trop brèves (SmolVLM) ou avec des détails inventés (race d'un animal, genre ou âge d'une personne). Évalué uniquement sur Flickr8k, en anglais, avec une seule consigne.