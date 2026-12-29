
import os
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from main import ChatbotModel, ChatbotAssistant

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
tokenize = ChatbotAssistant.tokenize_and_normalize
SEUIL = 0.5


def charger_phrases():
    with open(os.path.join(BASE_DIR, 'intents.json'), encoding='utf-8') as f:
        data = json.load(f)
    return [(p, i['tag']) for i in data['intents'] for p in i['patterns']]


def sac_de_mots(mots, vocabulaire):
    mots = set(mots)
    return [1 if m in mots else 0 for m in vocabulaire]


def entrainer_reseau(phrases, tags, epochs=200):
    """Entraîne le même réseau que main.py. Renvoie (modèle, vocabulaire)."""
    vocabulaire = sorted({m for p, _ in phrases for m in tokenize(p)})
    X = torch.tensor([sac_de_mots(tokenize(p), vocabulaire) for p, _ in phrases], dtype=torch.float32)
    y = torch.tensor([tags.index(t) for _, t in phrases], dtype=torch.long)

    modele = ChatbotModel(len(vocabulaire), len(tags))
    critere = nn.CrossEntropyLoss()
    optimiseur = optim.Adam(modele.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=True)

    for _ in range(epochs):
        modele.train()
        for bx, by in loader:
            optimiseur.zero_grad()
            critere(modele(bx), by).backward()
            optimiseur.step()
    modele.eval()
    return modele, vocabulaire


def predire_reseau(modele, vocabulaire, tags, texte):
    """Renvoie (tag, confiance), ou (None, 0) si aucun mot connu."""
    sac = sac_de_mots(tokenize(texte), vocabulaire)
    if sum(sac) == 0:
        return None, 0.0
    with torch.no_grad():
        proba = torch.softmax(modele(torch.tensor([sac], dtype=torch.float32)), dim=1)[0]
    conf, k = proba.max(0)
    return tags[k.item()], conf.item()


def entrainer_baseline(phrases):
    """Modèle simple : TF-IDF + régression logistique."""
    vect = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
    X = vect.fit_transform([p for p, _ in phrases])
    clf = LogisticRegression(max_iter=2000, C=10)
    clf.fit(X, [t for _, t in phrases])
    return vect, clf


def decouper(phrases, graine, part_test=0.25):
    """Cache 25 % des phrases de chaque sujet (il en reste au moins 2 pour l'entraînement)."""
    rng = random.Random(graine)
    par_tag = {}
    for p, t in phrases:
        par_tag.setdefault(t, []).append(p)
    train, test = [], []
    for t, liste in par_tag.items():
        rng.shuffle(liste)
        n_test = min(max(1, round(len(liste) * part_test)), len(liste) - 2)
        test += [(p, t) for p in liste[:n_test]]
        train += [(p, t) for p in liste[n_test:]]
    return train, test


if __name__ == '__main__':
    phrases = charger_phrases()
    tags = sorted({t for _, t in phrases})
    print(f"{len(phrases)} phrases, {len(tags)} sujets\n")

    # ---------- Expérience A ----------
    acc_reseau, acc_base = [], []
    for graine in range(5):
        random.seed(graine)
        torch.manual_seed(graine)
        train, test = decouper(phrases, graine)

        modele, vocab = entrainer_reseau(train, tags)
        bons = sum(predire_reseau(modele, vocab, tags, p)[0] == t for p, t in test)
        acc_reseau.append(bons / len(test))

        vect, clf = entrainer_baseline(train)
        pred = clf.predict(vect.transform([p for p, _ in test]))
        acc_base.append(float(np.mean([a == t for a, (_, t) in zip(pred, test)])))
        print(f"Découpage {graine + 1} ({len(test)} phrases cachées) : "
              f"réseau {acc_reseau[-1]:.1%} | baseline {acc_base[-1]:.1%}")

    print(f"\n[A] Moyenne sur 5 découpages : réseau {np.mean(acc_reseau):.1%} "
          f"(± {np.std(acc_reseau):.1%}) | baseline {np.mean(acc_base):.1%} (± {np.std(acc_base):.1%})")

    # ---------- Expérience B ----------
    with open(os.path.join(BASE_DIR, 'tests_externes.json'), encoding='utf-8') as f:
        ext = json.load(f)

    random.seed(0)
    torch.manual_seed(0)
    modele, vocab = entrainer_reseau(phrases, tags)
    vect, clf = entrainer_baseline(phrases)

    ok_reseau = ok_base = 0
    erreurs = []
    for texte, attendu in ext['dans_le_sujet']:
        tag, conf = predire_reseau(modele, vocab, tags, texte)
        if conf < SEUIL:
            tag = None
        ok_reseau += tag == attendu
        if tag != attendu:
            erreurs.append((texte, attendu, tag, conf))
        ok_base += clf.predict(vect.transform([texte]))[0] == attendu
    n = len(ext['dans_le_sujet'])

    rejets = 0
    for texte in ext['hors_sujet']:
        tag, conf = predire_reseau(modele, vocab, tags, texte)
        rejets += (tag is None or conf < SEUIL)

    print(f"\n[B] Phrases externes dans le sujet ({n}) : réseau {ok_reseau / n:.1%} | baseline {ok_base / n:.1%}")
    print(f"[B] Phrases hors sujet bien refusées ({len(ext['hors_sujet'])}) : "
          f"{rejets / len(ext['hors_sujet']):.1%} (réseau, seuil {SEUIL})")
    print("\nErreurs du réseau sur les phrases externes :")
    for texte, attendu, tag, conf in erreurs:
        print(f"  - « {texte} » : attendu {attendu}, obtenu {tag} (confiance {conf:.2f})")
