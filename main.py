import os
import re
import json
import random
import unicodedata
from datetime import datetime

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Dossier du script : permet de trouver intents.json même si on lance depuis un autre dossier
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MESSAGE_INCONNU = "Désolé, je n'ai pas compris. Pouvez-vous reformuler ? (Tapez « aide » pour voir mes sujets.)"


class ChatbotModel(nn.Module):
    """Petit réseau de neurones : 3 couches linéaires avec ReLU et dropout."""

    def __init__(self, input_size, output_size):
        super(ChatbotModel, self).__init__()

        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)  # évite que le réseau apprenne les phrases par cœur

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


class ChatbotAssistant:

    def __init__(self, intents_path, function_mappings=None):
        self.model = None
        self.intents_path = intents_path

        self.documents = []          # liste de (mots de la phrase, sujet)
        self.vocabulary = []         # tous les mots connus
        self.intents = []            # liste des sujets (tags)
        self.intents_responses = {}  # réponses possibles pour chaque sujet

        self.function_mappings = function_mappings  # fonctions liées à certains sujets

        self.X = None
        self.y = None

    @staticmethod
    def tokenize_and_normalize(text):
        
        text = text.lower()
        text = unicodedata.normalize('NFD', text)
        text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
        words = re.findall(r"[a-z0-9]+", text)
        return [w[:-1] if len(w) > 3 and w.endswith('s') else w for w in words]

    def bag_of_words(self, words):
        """Sac de mots : 1 si le mot du vocabulaire est dans la phrase, 0 sinon."""
        return [1 if word in words else 0 for word in self.vocabulary]

    def parse_intents(self):
        if not os.path.exists(self.intents_path):
            raise FileNotFoundError(f"Fichier introuvable : {self.intents_path}")

        with open(self.intents_path, 'r', encoding='utf-8') as f:
            intents_data = json.load(f)

        for intent in intents_data['intents']:
            if intent['tag'] not in self.intents:
                self.intents.append(intent['tag'])
                self.intents_responses[intent['tag']] = intent['responses']

            for pattern in intent['patterns']:
                pattern_words = self.tokenize_and_normalize(pattern)
                self.vocabulary.extend(pattern_words)
                self.documents.append((pattern_words, intent['tag']))

        self.vocabulary = sorted(set(self.vocabulary))

    def prepare_data(self):
        bags = []
        indices = []

        for words, tag in self.documents:
            bags.append(self.bag_of_words(words))
            indices.append(self.intents.index(tag))

        self.X = np.array(bags)
        self.y = np.array(indices)

    def train_model(self, batch_size, lr, epochs):
        X_tensor = torch.tensor(self.X, dtype=torch.float32)
        y_tensor = torch.tensor(self.y, dtype=torch.long)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model = ChatbotModel(self.X.shape[1], len(self.intents))

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0

            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            if (epoch + 1) % 20 == 0 or epoch == 0:
                print(f"Epoch {epoch + 1}: Loss: {running_loss / len(loader):.4f}")

    def save_model(self, model_path, dimensions_path):
        torch.save(self.model.state_dict(), model_path)

        with open(dimensions_path, 'w') as f:
            json.dump({'input_size': self.X.shape[1], 'output_size': len(self.intents)}, f)

    def load_model(self, model_path, dimensions_path):
        with open(dimensions_path, 'r') as f:
            dimensions = json.load(f)

        self.model = ChatbotModel(dimensions['input_size'], dimensions['output_size'])
        self.model.load_state_dict(torch.load(model_path, weights_only=True))

    def process_message(self, input_message, threshold=0.5):
        words = self.tokenize_and_normalize(input_message)
        bag = self.bag_of_words(words)

        # Aucun mot connu : impossible de faire une prédiction
        if sum(bag) == 0:
            return MESSAGE_INCONNU

        bag_tensor = torch.tensor([bag], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            predictions = self.model(bag_tensor)

        # softmax : transforme les scores en probabilités
        probabilities = torch.softmax(predictions, dim=1)
        confidence, predicted_class_index = torch.max(probabilities, dim=1)

        # Pas assez sûr : mieux vaut dire qu'on ne sait pas que répondre n'importe quoi
        if confidence.item() < threshold:
            return MESSAGE_INCONNU

        predicted_intent = self.intents[predicted_class_index.item()]

        # Certains sujets (heure, date...) appellent une fonction pour construire la réponse
        if self.function_mappings and predicted_intent in self.function_mappings:
            result = self.function_mappings[predicted_intent]()
            if result:
                return result

        if self.intents_responses.get(predicted_intent):
            return random.choice(self.intents_responses[predicted_intent])
        return None


# ----------------------------
# Fonctions liées aux sujets
# ----------------------------
def get_stocks():
    # Démonstration d'une fonction liée à un sujet : la liste est fictive
    stocks = ['APPLE', 'META', 'NVIDIA', 'GS', 'MSFT']
    return "Voici un exemple de portefeuille (données fictives) : " + ", ".join(random.sample(stocks, 3))


def get_time():
    return "Il est " + datetime.now().strftime("%H:%M") + "."


def get_date():
    jours = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
    mois = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
            "août", "septembre", "octobre", "novembre", "décembre"]
    now = datetime.now()
    return f"Nous sommes le {jours[now.weekday()]} {now.day} {mois[now.month - 1]} {now.year}."


if __name__ == '__main__':
    intents_path = os.path.join(BASE_DIR, 'intents.json')
    model_path = os.path.join(BASE_DIR, 'chatbot_model.pth')
    dimensions_path = os.path.join(BASE_DIR, 'dimensions.json')

    assistant = ChatbotAssistant(
        intents_path,
        function_mappings={'bourse': get_stocks, 'heure': get_time, 'date': get_date}
    )
    assistant.parse_intents()
    assistant.prepare_data()
    assistant.train_model(batch_size=8, lr=0.001, epochs=200)

    assistant.save_model(model_path, dimensions_path)

    print("\nChatbot prêt ! Tapez 'quit' pour quitter.")
    while True:
        message = input("Vous : ")
        if message.strip().lower() in ('quit', 'exit', 'q'):
            break
        print("Bot :", assistant.process_message(message))
