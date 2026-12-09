# HDDL-MA6
How does a Transformer's performance degrade when used on sequences longer than those seen during training ?

## Participants  
- Amelie Monzie
- Bidosessi Gambiala
- Mathis Mesnard

## Setup
### Mac/Linux
```
python -m venv .venv_nlp
source .venv_nlp/bin/activate
pip install -r 'requirements.txt'
python -m ipykernel install --user --name=venv_nlp --display-name "Python (.venv_nlp)"
```

### Windows
```
python -m venv .venv_nlp
.\.venv_nlp\Scripts\Activate.ps1
pip install -r 'requirements.txt'
python -m ipykernel install --user --name=venv_nlp --display-name "Python (.venv_nlp)"
```


## Roadmap

Dans un premier temps, nous souhaitons identifier le problème par nous-mêmes et fournir une figure qui l'atteste. L'idée est de repartir du TP n°4 et de modifier `tiny_dataset` en piochant des phrases de taille inférieure à `length_max` pour l'entraînement, et des phrases supérieures ou égales à ce seuil pour la partie test. Nous tracerons ensuite l'accuracy en fonction de la taille de la phrase issue du jeu de test. Nous testerons également différents seuils si le `raw_dataset` le permet.

Une fois la dégradation constatée, notre première hypothèse est d'intervenir sur le *positional encoding*, qui nous semble intuitivement être la cause la plus probable. L'article *« Test short, train long »* propose d'ajouter un terme dans le softmax du *scaled dot product attention*, qui remplace alors le *positional encoding* appliqué en amont du Transformer. Cette méthode, nommée ALiBi, sera implémentée dans le contexte du TP n°4. S'ensuivra le même diagnostic afin de vérifier si une amélioration notable se produit.

En cas d'échec, les autres pistes à considérer sont le rôle du softmax — et la manière dont il dilue l'information pour les séquences longues de tokens — ainsi que le surapprentissage (*overfitting*) du modèle sur les tailles de séquences d'entraînement, avec l'étude d'une pénalité adaptée pour y remédier.
