"""Does `fix_mistral_regex=True` change how Ministral's tokenizer splits our kind of text?

    python train/check_tokenizer_regex.py
"""

from transformers import AutoTokenizer

MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
SAMPLES = [
    "Hi, I need help registering my new address.",
    "I moved in on 15 November 2026. My postcode is 80802, and I'm from São Paulo.",
    "Wie lautet Ihre neue Anschrift? Straße, Hausnummer, Postleitzahl und Ort, bitte.",
    "Qual é o seu sobrenome? Moro na Rua Augusta 1500, apto 42, 01304-001 São Paulo.",
    '{"geburtsdatum": "14.03.1994", "neue_plz": "80802", "staatsangehoerigkeit": "Brasilien"}',
]


def main():
    stock = AutoTokenizer.from_pretrained(MODEL_ID)
    fixed = AutoTokenizer.from_pretrained(MODEL_ID, fix_mistral_regex=True)
    for text in SAMPLES:
        a, b = stock(text, add_special_tokens=False)["input_ids"], fixed(text, add_special_tokens=False)["input_ids"]
        print(f"{'SAME' if a == b else 'DIFF'} stock={len(a)} fixed={len(b)} {text[:50]!r}")
        if a != b:
            print("   stock:", stock.convert_ids_to_tokens(a)[:24])
            print("   fixed:", fixed.convert_ids_to_tokens(b)[:24])


if __name__ == "__main__":
    main()
