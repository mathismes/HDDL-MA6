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

<u>Premier objectif</u> : partir d'un modèle simple comme 'sentiment-analysis' et trouver un modèle 'pre-trained' qui précise le nombres de tokens max du dataset et ensuite faire de l'inférence avec des input de différentes tailles et évaluer la pertinence du modèle.
