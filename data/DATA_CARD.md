# Fiche des données

- **Jeu** : Flickr8k (~8 000 images, 5 légendes en anglais par image)
- **Source** : Hugging Face, identifiant `jxie/flickr8k`
- **Sous-ensemble utilisé** : 200 premières images du split test (réduit à cause des quotas de calcul gratuit ; le sujet recommande 500 à 2 000)
- **Références** : 5 légendes par image, 11,8 mots en moyenne
- **Licence et conditions d'usage** : images issues de Flickr, jeu destiné à la recherche ; licence exacte à confirmer avant toute redistribution
- **Prétraitement** : conversion RGB ; redimensionnement géré par le processor de chaque modèle
- **Limites connues** : légendes en anglais, scènes surtout quotidiennes, représentation inégale des populations, certaines références mentionnent l'origine ou la couleur de peau de personnes

Aucune donnée lourde n'est versionnée : lancer `python data/download_flickr8k.py --n 200`.