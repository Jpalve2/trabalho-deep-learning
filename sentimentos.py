# =========================
# Instalação (rodar no terminal antes)
# pip install transformers torch pandas
# =========================

# Imports
import pandas as pd
from transformers import pipeline, logging

# Evita logs desnecessários
logging.set_verbosity_error()

print("🔄 Carregando modelo...")

classifier = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

print("✅ Modelo carregado!\n")

# =========================
# Função de interpretação
# =========================
def interpretar(label):
    estrelas = int(label[0])
    if estrelas <= 2:
        return "NEGATIVO"
    elif estrelas == 3:
        return "NEUTRO"
    else:
        return "POSITIVO"

# =========================
# Testes
# =========================
testes = [
    "Esse produto é incrível!",
    "Muito ruim, odiei tudo.",
    "Mais ou menos, esperava mais.",
    "Atendimento excelente!",
    "Não gostei da experiência."
]

print("🧪 Rodando testes:\n")

for texto in testes:
    resultado = classifier(texto)[0]
    sentimento = interpretar(resultado["label"])

    print(f"Texto: {texto}")
    print(f"Sentimento: {sentimento}")
    print(f"Confiança: {round(resultado['score'], 4)}")
    print("-" * 50)

# =========================
# Parte interativa
# =========================
print("\n💬 Parte livre — digite o que quiser (ou 'sair'):\n")

while True:
    try:
        texto = input("Você: ")

        if texto.lower() in ["sair", "exit", "quit"]:
            print("👋 Encerrando...")
            break

        resultado = classifier(texto)[0]
        sentimento = interpretar(resultado["label"])

        print(f"🤖 Sentimento: {sentimento}")
        print(f"📊 Confiança: {round(resultado['score'], 4)}")
        print("-" * 50)

    except KeyboardInterrupt:
        print("\n👋 Encerrado manualmente.")
        break