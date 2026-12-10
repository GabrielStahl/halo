"""The language of a short assistant turn (eval/langid.py): told from stopwords or question words when only one
language has any, left unclassified when the evidence is thin or mixed."""

import pytest

from eval.langid import detect_language

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("Wie lautet Ihre Telefonnummer?", "de"),
        ("Haben Sie Haustiere?", "de"),
        ("Welches Land?", "de"),
        ("Ihre Hausnummer?\n\n*(Bisher fehlt nur die Hausnummer.)*", "de"),
        ("Você é fumante?", "pt"),
        ("Qual a cidade?", "pt"),
        ("Are you a smoker?", "en"),
        ("How many people will be moving in?", "en"),
        # An echoed e-mail address or name particle shows no language.
        ("Is your email anna.silva@gmail.com?", "en"),
        # A particle outside a name is a word of its language.
        ("Und Ihre E-Mail-Adresse?", "de"),
        ("Your landlord is Berliner Bau- und Wohnungsgenossenschaft von 1892 eG, correct?", "en"),
    ],
)
def test_short_turn_with_evidence_of_one_language_is_classified(text, lang):
    assert detect_language(text) == lang


@pytest.mark.parametrize(
    "text",
    [
        "Ok!",
        "Postleitzahl?",
        "Familienname: Kowalski",
        "Danke!",
        # One stopword and no question word is too little.
        "Ihre Postleitzahl?",
        # "was" is English as well as German.
        "Was it 12?",
        # Words of two languages: mixed, not classified.
        "Danke! Your postcode?",
        "What is die Hausnummer?",
        "E-mail: anna.silva@gmail.com?",
        # German words outside the stopword tables ("oder") make a Portuguese question mixed.
        "Qual a sua Steuer-ID oder Steuernummer?",
    ],
)
def test_short_turn_without_unambiguous_evidence_stays_unclassified(text):
    assert detect_language(text) is None
