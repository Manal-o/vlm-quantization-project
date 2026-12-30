# Réflexion éthique

- **Biais des légendes** : le jeu et les modèles peuvent reproduire des stéréotypes (genre, origine, âge). Nous n'avons pas mesuré ces biais de façon systématique.
- **Détails inventés** : les modèles ajoutent parfois des précisions invérifiables (race d'un chien, genre d'une personne). Dans un jeu de légendes destiné à une LoRA, ces erreurs seraient apprises : relecture humaine indispensable.
- **Droits des images et licences** : images Flickr destinées à la recherche ; aucune image n'est versionnée ; licences du jeu et des modèles à vérifier avant tout usage hors projet.
- **Limites des métriques** : CIDEr, BLEU, ROUGE et METEOR mesurent la ressemblance avec cinq références, pas l'exactitude de la description.
- **Impact de la quantification** : elle réduit le coût d'accès aux modèles mais peut diminuer la fiabilité sans que ce soit visible ; elle doit être évaluée sur la tâche visée.