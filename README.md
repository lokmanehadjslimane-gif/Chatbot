# 🤖 Chatbot en français avec PyTorch

Un petit chatbot qui reconnaît **l'intention** d'une phrase en français (91 sujets : IA, programmation, études, carrière, loisirs…) avec un réseau de neurones PyTorch. Le modèle est ensuite exporté pour tourner **directement dans le navigateur**, sans serveur.

👉 **Démo en ligne : [lokmanehadjslimane-gif.github.io/chat.html](https://lokmanehadjslimane-gif.github.io/chat.html)**

> Ce n'est **pas** un modèle de langage comme ChatGPT : il ne génère pas de texte. Il choisit un sujet parmi ceux qu'il a appris, puis renvoie une réponse que j'ai écrite à l'avance.

## Comment ça marche

1. **Prétraitement** : la phrase est mise en minuscules, les accents sont retirés, puis elle est découpée en mots (`j'ai` devient `j` et `ai`, le `s` final des pluriels est enlevé). Le lemmatiseur NLTK ne marche qu'en anglais, donc j'ai écrit ce traitement moi-même.
2. **Sac de mots** : la phrase devient un vecteur de 0 et de 1 (le mot du vocabulaire est présent ou non).
3. **Réseau de neurones** : 3 couches (128 → 64 → nombre de sujets) avec ReLU et dropout. Il prédit une probabilité pour chaque sujet (softmax).
4. **Seuil de confiance** : si la probabilité maximale est inférieure à 0,5, le bot répond qu'il n'a pas compris, au lieu de répondre n'importe quoi.
5. **Réponse** : une réponse du sujet choisi, ou le résultat d'une fonction (heure, date).
6. **Export web** : `export_model.py` copie les poids du réseau dans `chat.html`. Le navigateur refait les mêmes calculs en JavaScript. J'ai vérifié que les prédictions sont identiques à celles de Python.

## D'où vient le projet

La structure de départ (classe `ChatbotAssistant`, sac de mots, réseau simple) vient d'un tutoriel YouTube de NeuralNine sur les chatbots avec PyTorch. Ce que j'ai fait en plus :

- adapter tout le prétraitement au **français** ;
- corriger plusieurs bugs du code de départ (fautes de frappe sur le vocabulaire, `__main__`, méthodes mal appelées…) ;
- passer de 5 à **91 sujets** et environ **860 phrases d'exemple**, en français ;
- ajouter le **seuil de confiance** ;
- créer l'**interface web** et l'export du modèle en JavaScript ;
- **mesurer les performances** avec `evaluate.py` (voir plus bas).

J'ai aussi utilisé un assistant IA (Claude) pour m'aider à déboguer, structurer le projet et écrire une partie du code. Je comprends et peux expliquer chaque partie.

## Résultats

Le script `evaluate.py` compare mon réseau de neurones à un modèle simple : **TF-IDF + régression logistique** (scikit-learn).

**A. Phrases d'exemple cachées** (25 % des phrases de chaque sujet retirées de l'entraînement, moyenne sur 5 découpages)

| Modèle | Précision |
|---|---|
| Réseau de neurones | 40,2 % (± 2,1) |
| TF-IDF + régression logistique | 40,3 % (± 3,3) |

**B. 50 phrases écrites à part** (`tests_externes.json`, jamais utilisées pour construire les données)

| Modèle | Précision |
|---|---|
| Réseau de neurones | 76 % (38 / 50) |
| TF-IDF + régression logistique | 86 % (43 / 50) |

**Phrases hors sujet** (15 phrases) : seulement **4 sur 15** sont bien refusées par le seuil de confiance.

### Ce que j'en retiens

- Mon réseau ne fait **pas mieux** que le modèle simple, et il est même moins bon sur les phrases externes. Avec seulement une dizaine de phrases par sujet, un réseau n'a pas vraiment d'avantage.
- Le bot se trompe surtout entre des sujets proches (par exemple *LLM* et *NLP*, *études* et *carrière*) et avec les mots rares qu'il n'a jamais vus.
- Le seuil de confiance est **insuffisant** : le réseau reste très sûr de lui même quand la phrase est hors sujet.
- Mes phrases d'exemple ont été écrites par une seule personne, donc le test A est sévère et le test B reste lui aussi limité (50 phrases).

## Lancer le projet

```bash
git clone https://github.com/lokmanehadjslimane-gif/Chatbot.git
cd Chatbot
pip install -r requirements.txt

python main.py            # entraîne le modèle et lance le chat dans le terminal
python evaluate.py        # mesure les performances (environ 3 minutes)
python export_model.py    # régénère chat.html (site web) après modification de intents.json
```

## Structure

```
├── main.py               # modèle, entraînement et chat dans le terminal
├── evaluate.py           # évaluation + comparaison avec un modèle simple
├── export_model.py       # export du modèle vers chat.html
├── chat_template.html    # modèle de la page web
├── intents.json          # sujets, phrases d'exemple et réponses
├── tests_externes.json   # phrases de test écrites à part
├── requirements.txt
└── README.md
```

Pour ajouter un sujet, copiez un bloc de `intents.json` (`tag`, `patterns`, `responses`), mettez au moins 8 phrases variées, puis relancez l'entraînement.

## Pistes d'amélioration

- Ajouter une classe « hors sujet » avec des exemples de phrases que le bot ne doit pas comprendre.
- Remplacer le sac de mots par des **embeddings** de phrases, pour mieux gérer les synonymes et les mots inconnus.
- Augmenter les données (plus de phrases par sujet, reformulations).
- Tester un vrai modèle de langage avec une approche RAG, derrière une petite API.
