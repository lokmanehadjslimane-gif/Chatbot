import os
import json

from main import ChatbotAssistant, BASE_DIR, MESSAGE_INCONNU

assistant = ChatbotAssistant(os.path.join(BASE_DIR, 'intents.json'))
assistant.parse_intents()
assistant.prepare_data()
assistant.train_model(batch_size=8, lr=0.001, epochs=200)
assistant.model.eval()


def r(t):
    return [[round(v, 5) for v in row] for row in t.detach().tolist()]


def r1(t):
    return [round(v, 5) for v in t.detach().tolist()]


m = assistant.model
data = {
    "vocabulary": assistant.vocabulary,
    "intents": assistant.intents,
    "responses": assistant.intents_responses,
    "unknown": MESSAGE_INCONNU,
    "threshold": 0.5,
    "layers": [
        {"w": r(m.fc1.weight), "b": r1(m.fc1.bias)},
        {"w": r(m.fc2.weight), "b": r1(m.fc2.bias)},
        {"w": r(m.fc3.weight), "b": r1(m.fc3.bias)},
    ],
}
payload = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')

with open(os.path.join(BASE_DIR, 'chat_template.html'), encoding='utf-8') as f:
    html = f.read().replace('__MODEL_JSON__', payload)

out = os.path.join(BASE_DIR, 'chat.html')
with open(out, 'w', encoding='utf-8') as f:
    f.write(html)

print(f"\nOK : {out} ({os.path.getsize(out) // 1024} Ko) - {len(assistant.intents)} sujets, "
      f"{len(assistant.vocabulary)} mots")
