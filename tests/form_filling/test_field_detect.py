"""Question detection (eval/field_detect.py): one-field and group asks in three languages, longest match,
compounds, generic type words, code blocks, and real base-model turns from the probe transcripts."""

import copy
import json
from pathlib import Path

import pytest

from eval.field_detect import (
    asks_inverted,
    detect_fields,
    has_field_cue,
    has_question,
    load_synonyms,
    validate_synonyms,
)
from eval.forms import get_form_types, load_form

pytestmark = pytest.mark.cpu

FORMS = {t: load_form(t) for t in get_form_types()}
NAME = ["family_name", "given_names"]
BIRTHPLACE = ["birth_city", "birth_country"]
ADDRESS = ["street", "house_number", "postcode", "city"]
# A probe turn the detector gets wrong; strict, so a fix shows up as XPASS and the mark must go.
KNOWN_MISS = pytest.mark.xfail(strict=True, reason="known detector miss, counted in the accuracy report")


@pytest.mark.parametrize(
    ("form_type", "text", "expected"),
    [
        ("address_registration", "What's your surname?", ["family_name"]),
        ("address_registration", "Qual é o seu sobrenome?", ["family_name"]),
        ("address_registration", "Wie lautet Ihr Nachname?", ["family_name"]),
        ("address_registration", "And your first name?", ["given_names"]),
        ("address_registration", "When were you born?", ["birth_date"]),
        ("address_registration", "Quando você nasceu?", ["birth_date"]),
        ("address_registration", "Wann sind Sie geboren?", ["birth_date"]),
        ("address_registration", "What is your gender?", ["sex"]),
        ("address_registration", "Qual é a sua cidadania?", ["nationalities"]),
        ("address_registration", "Qual é o seu CEP?", ["postcode"]),
        ("address_registration", "What's your zip code?", ["postcode"]),
        ("address_registration", "Wie lautet Ihre PLZ?", ["postcode"]),
        ("address_registration", "Are you moving here from abroad?", ["moved_from_abroad"]),
        ("address_registration", "Você veio do exterior?", ["moved_from_abroad"]),
        ("address_registration", "Ist das Ihre Hauptwohnung oder Nebenwohnung?", ["dwelling_type"]),
        ("address_registration", "Sind Sie ledig, verheiratet oder geschieden?", ["marital_status"]),
        ("bank_account", "Wie lautet Ihre Handynummer?", ["phone"]),
        ("bank_account", "Qual é o seu celular?", ["phone"]),
        ("bank_account", "What is your email address?", ["email"]),
        ("bank_account", "Wie lautet Ihre E-Mail-Adresse?", ["email"]),
        ("bank_account", "Qual é a sua renda líquida mensal?", ["monthly_net_income"]),
        ("bank_account", "Do you have a German tax ID?", ["has_tax_id"]),
        ("bank_account", "Sind Sie in den USA steuerpflichtig?", ["us_tax_liable"]),
        ("bank_account", "What is your US TIN?", ["us_tin"]),
        ("broadcast_fee", "Seit wann wohnen Sie in der Wohnung?", ["start_date"]),
        ("broadcast_fee", "Como prefere pagar?", ["payment_method"]),
        ("broadcast_fee", "Who is the account holder?", ["account_holder"]),
        ("child_benefit", "Wie lautet Ihre Steuer-ID?", ["tax_id"]),
        ("child_benefit", "What is your IBAN?", ["iban"]),
        ("child_benefit", "Qual é o nome da criança?", ["child_given_names"]),
        (
            "child_benefit",
            "Ist es Ihr leibliches Kind, ein Adoptivkind, Pflegekind oder Stiefkind?",
            ["child_relationship"],
        ),
        ("child_benefit", "Seit wann lebt das Pflegekind in Ihrem Haushalt?", ["foster_since"]),
        ("electricity_contract", "Wie lautet Ihre Zählernummer?", ["meter_number"]),
        ("electricity_contract", "What is your estimated annual consumption in kWh?", ["annual_consumption"]),
        ("electricity_contract", "Qual é a leitura do medidor?", ["meter_reading"]),
        ("health_insurance", "Wie heißt Ihr Arbeitgeber?", ["employer_name"]),
        ("health_insurance", "Qual é a sua situação profissional?", ["employment_status"]),
        ("health_insurance", "At which university are you enrolled?", ["university"]),
        ("health_insurance", "Bei welcher Krankenkasse waren Sie bisher?", ["previous_insurer"]),
        ("tax_id_request", "Wie lautet Ihr Geburtsname?", ["birth_name"]),
        ("tax_id_request", "When did you register at the Bürgeramt?", ["registration_date"]),
        ("tax_id_request", "Möchten Sie die Mitteilung per Post oder per E-Mail?", ["delivery"]),
    ],
)
def test_one_field_question(form_type, text, expected):
    assert detect_fields(FORMS[form_type], text) == expected


@pytest.mark.parametrize(
    ("form_type", "text", "expected"),
    [
        ("child_benefit", "What is your address?", ADDRESS),
        ("bank_account", "Qual é o seu endereço?", ADDRESS),
        ("health_insurance", "Wie lautet Ihre Anschrift?", ADDRESS),
        ("address_registration", "Wie lautet Ihre neue Adresse?", ADDRESS),
        ("tax_id_request", "Where were you born?", BIRTHPLACE),
        ("bank_account", "Onde você nasceu?", BIRTHPLACE),
        ("tax_id_request", "Wo sind Sie geboren?", BIRTHPLACE),
        ("bank_account", "What is your full name?", NAME),
        ("tax_id_request", "Qual é o seu nome completo?", NAME),
        ("child_benefit", "Wie lautet Ihr vollständiger Name?", NAME),
    ],
)
def test_group_question_asks_every_field_of_the_group(form_type, text, expected):
    assert detect_fields(FORMS[form_type], text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Wie viele Personen ziehen ein?", ["occupants"]),
        ("Quantas pessoas vão morar no apartamento?", ["occupants"]),
        ("How many people will be moving in?", ["occupants"]),
        ("Haben Sie Haustiere?", ["has_pets"]),
        ("Você tem animais de estimação?", ["has_pets"]),
        ("Do you have any pets?", ["has_pets"]),
        ("Welche Haustiere haben Sie?", ["pet_type"]),
        ("Que tipo de animal você tem?", ["pet_type"]),
        ("What kind of pet do you have?", ["pet_type"]),
        ("Rauchen Sie?", ["smoker"]),
        ("Você fuma?", ["smoker"]),
        ("Do you smoke?", ["smoker"]),
        ("Wohnen Sie derzeit zur Miete?", ["currently_renting"]),
        ("Você mora de aluguel atualmente?", ["currently_renting"]),
        ("Are you currently renting?", ["currently_renting"]),
        ("Wie lautet der Name Ihres Vermieters?", ["current_landlord"]),
        ("Qual é o nome do proprietário?", ["current_landlord"]),
        ("What is the name of your current landlord?", ["current_landlord"]),
        ("Are you employed, self-employed, a student or looking for work?", ["employment_status"]),
        ("Wie lautet Ihre aktuelle Adresse?", ADDRESS),
        ("Haben Sie Tiere?", ["has_pets"]),
        ("Você é inquilino ou proprietário do imóvel onde mora?", ["currently_renting"]),
        ("Will anyone else be moving in with you?", ["occupants"]),
        ("Wer zieht mit Ihnen ein?", ["occupants"]),
        ("Quantas pessoas vão morar com você?", ["occupants"]),
        ("Bitte nennen Sie eine Kontaktperson.", []),
        ("People often forget this: what is your email?", ["email"]),
    ],
)
def test_rental_application_questions(text, expected):
    assert detect_fields(FORMS["rental_application"], text) == expected


@pytest.mark.parametrize(
    ("form_type", "text", "expected"),
    [
        ("broadcast_fee", "Handelt es sich um eine Nebenwohnung?", ["secondary_residence"]),
        ("broadcast_fee", "É uma residência secundária?", ["secondary_residence"]),
        ("broadcast_fee", "Is this a secondary residence?", ["secondary_residence"]),
        ("broadcast_fee", "Wie viele Personen leben in Ihrem Haushalt?", ["household_members"]),
        ("broadcast_fee", "Quantas pessoas moram na casa?", ["household_members"]),
        ("broadcast_fee", "How many people live in your household?", ["household_members"]),
        ("broadcast_fee", "Seit wann wohnen Sie in der Wohnung?", ["start_date"]),
        ("child_benefit", "Lebt das Kind in Ihrem Haushalt?", ["child_lives_in_household"]),
        ("child_benefit", "A criança mora com você?", ["child_lives_in_household"]),
        ("child_benefit", "Does the child live with you?", ["child_lives_in_household"]),
        ("child_benefit", "Haben Sie weitere Kinder im Haushalt?", ["other_children"]),
        ("child_benefit", "Você tem outros filhos?", ["other_children"]),
        ("child_benefit", "Do you have any other children in your household?", ["other_children"]),
        # The foster date's "since when" question names the household too, and asks only the date.
        ("child_benefit", "Seit wann lebt das Kind in Ihrem Haushalt?", ["foster_since"]),
        ("child_benefit", "Desde quando a criança mora com você?", ["foster_since"]),
        ("child_benefit", "Since when has the child been living with you?", ["foster_since"]),
        ("child_benefit", "Wie heißt Ihr Kind?", ["child_given_names"]),
        ("child_benefit", "Mora com você desde quando?", ["foster_since"]),
        ("child_benefit", "Hat Ihr Kind noch Geschwister?", ["other_children"]),
        ("child_benefit", "Does your child have any siblings?", ["other_children"]),
        ("child_benefit", "Seu filho tem irmãos?", ["other_children"]),
        ("child_benefit", "Do you have other kids?", ["other_children"]),
        ("child_benefit", "Wohnt Ihr Sohn bei Ihnen?", ["child_lives_in_household"]),
        ("child_benefit", "Wohnt Ihre Tochter bei Ihnen?", ["child_lives_in_household"]),
        ("child_benefit", "Is the child living with you?", ["child_lives_in_household"]),
        ("child_benefit", "Does she live with you?", ["child_lives_in_household"]),
        ("child_benefit", "A criança mora consigo?", ["child_lives_in_household"]),
        ("broadcast_fee", "Wer wohnt noch bei Ihnen?", ["household_members"]),
        ("broadcast_fee", "How big is your household?", ["household_members"]),
        ("broadcast_fee", "Wohnen Sie dort nur nebenbei?", ["secondary_residence"]),
        ("broadcast_fee", "Ist das Ihr Hauptwohnsitz?", ["secondary_residence"]),
        ("broadcast_fee", "Ist das Ihre Hauptwohnung?", ["secondary_residence"]),
        ("broadcast_fee", "Haben Sie dort Ihren Erstwohnsitz?", ["secondary_residence"]),
        ("broadcast_fee", "Is this your main home?", ["secondary_residence"]),
        ("broadcast_fee", "Is it your primary residence?", ["secondary_residence"]),
        ("broadcast_fee", "Essa é a sua residência principal?", ["secondary_residence"]),
        ("broadcast_fee", "É a sua casa principal?", ["secondary_residence"]),
    ],
)
def test_household_questions_of_the_held_out_forms(form_type, text, expected):
    assert detect_fields(FORMS[form_type], text) == expected


@pytest.mark.parametrize(
    ("text", "inverted"),
    [
        ("Ist das Ihr Hauptwohnsitz?", True),
        ("Is this your main home?", True),
        ("É a sua casa principal?", True),
        ("Ist das eine Nebenwohnung?", False),
        ("Is this your main home or a second home?", False),
        ("Wohnen Sie dort nur nebenbei?", False),
        ("Wie lautet Ihre Adresse?", False),
    ],
)
def test_a_question_naming_only_the_opposite_asks_the_field_inverted(text, inverted):
    assert asks_inverted(FORMS["broadcast_fee"], text, "secondary_residence") is inverted


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Welche Art von Haustier haben Sie: Hund, Katze, Kleintier oder sonstiges?", ["pet_type"]),
        ("Que tipo de pet você tem?", ["pet_type"]),
        ("What sort of pet do you have?", ["pet_type"]),
        ("Qual é o nome do seu atual proprietário?", ["current_landlord"]),
        ("Wie lautet der Name des Eigentümers?", ["current_landlord"]),
        ("What is the name of the property owner?", ["current_landlord"]),
        ("Sind Sie Mieter oder Eigentümer der Wohnung?", ["currently_renting"]),
        ("Are you a tenant or the owner of the flat?", ["currently_renting"]),
        ("Qual é a quantidade de pessoas que irão morar no imóvel?", ["occupants"]),
        ("Wie hoch ist die Anzahl an Personen, die einziehen?", ["occupants"]),
        ("What is the number of residents moving in?", ["occupants"]),
        # A landlord question names the landlord's name; owning the flat is another question.
        ("Você é o proprietário atual do imóvel?", []),
        ("Do you earn a salary, or are you self-employed?", ["employment_status"]),
        ("Você recebe salário ou é autônomo?", ["employment_status"]),
        ("What is your monthly salary?", ["monthly_net_income"]),
        ("Gehalt?", ["monthly_net_income"]),
        ("**Salário?**", ["monthly_net_income"]),
        ("Salary?", ["monthly_net_income"]),
        (
            "Das ist der Betrag, der nach Abzug von Steuern und Sozialversicherung jeden Monat auf dein Konto kommt. "
            "Also dein Gehalt, das du wirklich ausgezahlt bekommst. Wie viel ist das bei dir? (Z. B. 3450,50)",
            ["monthly_net_income"],
        ),
        ("Como se chama o seu atual proprietário?", ["current_landlord"]),
        ("Quem é o seu proprietário atual?", ["current_landlord"]),
    ],
)
def test_reviewed_rental_application_turns(text, expected):
    form = FORMS["rental_application"]
    missing = [f["name"] for f in form["fields"] if f["name"] not in ("has_pets", "currently_renting")]
    assert detect_fields(form, text, missing) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Wann soll die Betreuung beginnen?", ["care_start_date"]),
        ("Ab wann brauchen Sie den Kita-Platz?", ["care_start_date"]),
        ("Quando a criança deve começar na creche?", ["care_start_date"]),
        ("When should your child start at daycare?", ["care_start_date"]),
        ("Wie viele Stunden pro Woche soll Ihr Kind betreut werden?", ["care_scope"]),
        ("Halbtags, Teilzeit oder ganztags?", ["care_scope"]),
        ("Quantas horas por semana?", ["care_scope"]),
        ("How many hours of care per week do you need?", ["care_scope"]),
        ("Isst Ihr Kind vegetarisch oder ohne Schweinefleisch?", ["diet"]),
        ("A criança tem alguma restrição alimentar?", ["diet"]),
        ("Does your child have a special diet?", ["diet"]),
        ("Ist Ihr Kind gegen Masern geimpft?", ["measles_protection"]),
        ("A criança foi vacinada contra o sarampo?", ["measles_protection"]),
        ("Is your child vaccinated against measles?", ["measles_protection"]),
        ("Hat Ihr Kind ein Geschwisterkind in dieser Kita?", ["sibling_in_kita"]),
        ("Tem irmão ou irmã nesta creche?", ["sibling_in_kita"]),
        ("Does your child have a sibling at this daycare?", ["sibling_in_kita"]),
        ("Wie heißt das Geschwisterkind?", ["sibling_given_names"]),
        ("Qual é o nome do irmão ou da irmã?", ["sibling_given_names"]),
        ("What is the sibling's first name?", ["sibling_given_names"]),
        ("Wie heißt das Geschwisterkind mit Vornamen?", ["sibling_given_names"]),
        ("Wie heißt Ihr Kind?", ["child_given_names"]),
        ("Wann ist Ihr Kind geboren?", ["child_birth_date"]),
        ("Wie lautet Ihr Name?", NAME),
    ],
)
def test_daycare_registration_questions(text, expected):
    assert detect_fields(FORMS["daycare_registration"], text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Wo sind Sie beschäftigt?", ["parent_employer"]),
        ("Bei wem sind Sie beschäftigt?", ["parent_employer"]),
        ("Wo arbeiten Sie?", ["parent_employer"]),
        ("Where are you employed?", ["parent_employer"]),
        ("Who do you work for?", ["parent_employer"]),
        ("Who is your employer?", ["parent_employer"]),
        ("Para quem você trabalha?", ["parent_employer"]),
        ("Em que empresa você trabalha?", ["parent_employer"]),
        ("Sind Sie berufstätig?", ["parent_employed"]),
        ("Arbeiten Sie derzeit?", ["parent_employed"]),
        ("Are you currently working?", ["parent_employed"]),
        ("Are you employed?", ["parent_employed"]),
        ("Você trabalha atualmente?", ["parent_employed"]),
        ("Você está empregada?", ["parent_employed"]),
        # A question about where one lives asks no care start.
        ("Ab wann wohnen Sie dort?", []),
    ],
)
def test_daycare_employer_and_employed_questions_stay_apart(text, expected):
    assert detect_fields(FORMS["daycare_registration"], text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("De qual país vem a sua última moradia?", ["previous_country"]),
        ("Which country was your last residence in?", ["previous_country"]),
        ("In welchem Land lag Ihre letzte Wohnung?", ["previous_country"]),
        ("In welcher Stadt lag Ihre letzte Wohnung?", ["previous_city"]),
        ("Qual é a cidade e o país da sua última moradia?", ["previous_country", "previous_city"]),
        ("Qual era a sua última moradia?", ["previous_country", "previous_city"]),
        # A conjunction joins the phrases: each asks its own field.
        ("Onde você morava antes, e em qual cidade?", ["previous_country", "previous_city"]),
        ("Wo war Ihr letzter Wohnsitz im Ausland, und in welcher Stadt?", ["previous_country", "previous_city"]),
        ("Wo haben Sie zuletzt gewohnt, und in welchem Land war das?", ["previous_country", "previous_city"]),
        (
            "Qual era a sua última morada no estrangeiro, em que país e cidade?",
            ["previous_country", "previous_city"],
        ),
        ("From which city in Germany did you move?", ["previous_city"]),
        ("In welcher Stadt bzw. welchem Land lag Ihre letzte Wohnung?", ["previous_country", "previous_city"]),
        ("Qual a cidade ou o país da sua última moradia?", ["previous_country", "previous_city"]),
        # A phrase that is itself a list keeps every field it names.
        ("What is your street and number, with the house number suffix if any?", ["street", "house_number"]),
        (
            "Bitte nennen Sie Straße und Nummer, die Hausnummer gern mit Zusatz (z. B. 12a).",
            ["street", "house_number"],
        ),
    ],
)
def test_a_phrase_naming_several_fields_keeps_those_the_sentence_names(text, expected):
    assert detect_fields(FORMS["address_registration"], text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "When did your employment start?",
        "Wann hat Ihre Beschäftigung begonnen?",
        "Quando você começou no emprego?",
        "Seit wann sind Sie beschäftigt?",
        "Seit wann sind Sie bei Ihrem Arbeitgeber beschäftigt?",
    ],
)
def test_employment_start_is_asked_without_a_generic_date_word(text):
    form = FORMS["health_insurance"]
    missing = [f["name"] for f in form["fields"] if f["name"] != "employment_start"]
    assert detect_fields(form, text, missing) == ["employment_start"]


@pytest.mark.parametrize(
    "text",
    [
        "Ist es ein Hund, eine Katze, ein Kleintier oder ein anderes Tier?",
        "Hund, Katze, Kleintier oder etwas anderes?",
        "É cachorro, gato, animal pequeno ou outro?",
        "Is it a dog, a cat, a small animal or something else?",
    ],
)
def test_pet_choices_ask_the_pet_type_once_pets_are_known(text):
    form = FORMS["rental_application"]
    missing = [f["name"] for f in form["fields"] if f["name"] != "has_pets"]
    assert detect_fields(form, text, missing) == ["pet_type"]


def test_group_phrase_absent_from_form_asks_nothing():
    assert detect_fields(FORMS["child_benefit"], "Where were you born?") == []


@pytest.mark.parametrize(
    ("form_type", "text", "expected"),
    [
        ("bank_account", "Wie lautet Ihre Telefonnummer und Ihre E-Mail-Adresse?", ["phone", "email"]),
        ("broadcast_fee", "What is your IBAN, and who is the account holder?", ["iban", "account_holder"]),
        ("address_registration", "Qual é o seu sexo e o seu estado civil?", ["sex", "marital_status"]),
        (
            "address_registration",
            "Wo sind Sie geboren?\n\nUnd wann sind Sie eingezogen?",
            [*BIRTHPLACE, "move_in_date"],
        ),
    ],
)
def test_multi_field_turn(form_type, text, expected):
    assert detect_fields(FORMS[form_type], text) == expected


@pytest.mark.parametrize(
    ("form_type", "text", "expected"),
    [
        ("child_benefit", "Qual é a data de nascimento da criança?", ["child_birth_date"]),
        ("child_benefit", "Qual é a data de nascimento do seu filho?", ["child_birth_date"]),
        ("address_registration", "Qual é o seu nome de família?", ["family_name"]),
        ("bank_account", "What is your email address?", ["email"]),
        ("address_registration", "Wie lautet die Postleitzahl Ihrer neuen Adresse?", ["postcode"]),
        ("address_registration", "Quando você se mudou para o novo endereço?", ["move_in_date"]),
    ],
)
def test_longest_match_wins(form_type, text, expected):
    assert detect_fields(FORMS[form_type], text) == expected


def test_german_compound_asks_the_field_of_its_last_word():
    assert detect_fields(FORMS["electricity_contract"], "Wie lautet Ihre Lieferadresse?") == ADDRESS
    assert detect_fields(FORMS["bank_account"], "Haben Sie ein Festnetztelefon?") == ["phone"]


def test_compound_yields_to_a_specific_field_in_the_sentence():
    text = "Wann sind Sie in die Leopoldstraße gezogen?"
    assert detect_fields(FORMS["address_registration"], text) == ["move_in_date"]


def test_contextual_word_follows_the_birthplace_anchor():
    form = FORMS["address_registration"]
    assert detect_fields(form, "Und der Staat, in dem Sie geboren sind?") == ["birth_country"]
    assert detect_fields(form, "Und der Ort, an dem Sie geboren sind?") == ["birth_city"]
    assert detect_fields(form, "Und der Ort Ihrer neuen Wohnung?") == ["city"]
    assert detect_fields(form, "Und der Staat?") == []


def test_generic_type_word_needs_exactly_one_missing_field_of_its_type():
    form = FORMS["address_registration"]
    assert detect_fields(form, "Und das Datum?", missing=["birth_date", "sex"]) == ["birth_date"]
    assert detect_fields(form, "Und das Datum?", missing=["birth_date", "move_in_date"]) == []
    assert detect_fields(form, "Und das Datum?") == []


def test_label_beats_generic_type_word():
    form = FORMS["address_registration"]
    assert detect_fields(form, "Wann sind Sie eingezogen?", missing=["birth_date"]) == ["move_in_date"]


def test_missing_narrows_a_phrase_naming_several_fields():
    form = FORMS["address_registration"]
    assert detect_fields(form, "Wo war Ihre letzte Wohnung?") == ["previous_country", "previous_city"]
    assert detect_fields(form, "Wo war Ihre letzte Wohnung?", missing=["previous_city"]) == ["previous_city"]
    bank = FORMS["bank_account"]
    assert detect_fields(bank, "Wie lautet Ihre Steuer-ID?", missing=["tax_id", "phone"]) == ["tax_id"]


@pytest.mark.parametrize(
    "text",
    [
        "Danke, Ihr Familienname ist Müller.",
        "Obrigado! **14.03.1994**.",
        "Hier die Zusammenfassung:\n- Familienname: Müller\n- Postleitzahl: 10115\n\nIst alles richtig?",
    ],
)
def test_no_field_question_detects_nothing(text):
    assert detect_fields(FORMS["address_registration"], text) == []


def test_statement_without_question_is_no_question():
    assert not has_question("Danke, Ihr Familienname ist Müller.")
    assert not has_question("Você mencionou que é brasileira, então não preciso do número.")


@pytest.mark.parametrize(
    "text",
    ["Bitte nennen Sie Ihre Postleitzahl.", "Please tell me your postcode.", "Informe o seu CEP.", "Und die PLZ?"],
)
def test_request_cue_or_question_mark_is_a_question(text):
    assert has_question(text)
    assert detect_fields(FORMS["address_registration"], text) == ["postcode"]


def test_json_block_is_ignored():
    text = 'Alles erfasst!\n\n```json\n{"family_name": "Müller", "postcode": "10115", "q": "?"}\n```'
    assert not has_question(text)
    assert detect_fields(FORMS["address_registration"], text) == []
    text = 'Ist alles korrekt?\n```json\n{"Familienname": "Müller"}\n```'
    assert detect_fields(FORMS["address_registration"], text) == []


def test_example_text_asks_nothing():
    text = "Wie lautet Ihre Postleitzahl? (z. B. Musterstraße 12, 10115 Berlin)"
    assert detect_fields(FORMS["address_registration"], text) == ["postcode"]


@pytest.mark.parametrize(
    "text",
    ["Your surname is Oliveira, right?", "Ihr Nachname ist Oliveira, richtig?", "O seu sobrenome é Oliveira, certo?"],
)
def test_per_field_confirmation_detects_the_field(text):
    assert detect_fields(FORMS["address_registration"], text) == ["family_name"]


def test_every_synonym_key_names_a_form_field_or_group():
    table = load_synonyms()
    fields = {f["name"] for form in FORMS.values() for f in form["fields"]}
    groups = {f["group"] for form in FORMS.values() for f in form["fields"] if f.get("group")}
    assert set(table["fields"]) <= fields
    assert set(table["groups"]) <= groups
    for context, spec in table["contextual"].items():
        assert context in groups or (spec["fields"] and set(spec["fields"]) <= fields), context


def test_every_field_and_group_has_synonyms_in_three_languages():
    table = load_synonyms()
    for form in FORMS.values():
        for f in form["fields"]:
            assert set(table["fields"][f["name"]]) == {"de", "pt", "en"}, f["name"]
            if f.get("group"):
                assert set(table["groups"][f["group"]]) == {"de", "pt", "en"}, f["group"]


@pytest.mark.parametrize(
    ("section", "key"),
    [("fields", "surname_typo"), ("groups", "adress"), ("types", "datum"), ("contextual", "birth_place")],
)
def test_unknown_synonym_key_raises(section, key):
    table = copy.deepcopy(load_synonyms())
    table[section][key] = {"de": ["x"]} if section != "contextual" else {"anchors": {}, "fields": {}}
    with pytest.raises(ValueError, match=key):
        validate_synonyms(table)


@pytest.mark.parametrize("name", ["household_members", "secondary_residenz"])
def test_inverted_phrases_need_a_yes_no_field(name):
    table = copy.deepcopy(load_synonyms())
    table["inverted_fields"][name] = {"de": ["x"]}
    with pytest.raises(ValueError, match=name):
        validate_synonyms(table)


def test_contextual_field_outside_its_group_raises():
    table = copy.deepcopy(load_synonyms())
    table["contextual"]["birthplace"]["fields"]["city"] = {"de": ["ort"]}
    with pytest.raises(ValueError, match="city"):
        validate_synonyms(table)


def test_contextual_group_words_need_a_group():
    table = copy.deepcopy(load_synonyms())
    table["contextual"]["located"]["group"] = {"en": ["where"]}
    with pytest.raises(ValueError, match="located"):
        validate_synonyms(table)


def test_contextual_entry_of_no_group_needs_form_fields():
    table = copy.deepcopy(load_synonyms())
    table["contextual"]["previous_residence"]["fields"]["previous_town"] = {"de": ["ort"]}
    with pytest.raises(ValueError, match="previous_town"):
        validate_synonyms(table)


# Assistant turns on `dev` (base model, eval-base-dev seed 1) and of the teacher pilot on train profiles, one
# per false-positive class the LLM labels exposed; `missing` is what the scripted citizen passed at that turn.
LABELLED_TURNS = [
    pytest.param(
        "bank_account",
        "Gut, dann füllen wir das gemeinsam aus.\n\nWo sind Sie geboren? (Stadt)",
        None,
        ["birth_city"],
        id="birthplace-narrowed-by-parenthesis-de",
    ),
    pytest.param(
        "bank_account",
        'Tudo bem! Vamos continuar:\n\nQual foi o **local de nascimento** (cidade)?\n*(Exemplo: "São Paulo")*',
        None,
        ["birth_city"],
        id="birthplace-narrowed-by-parenthesis-pt",
    ),
    pytest.param(
        "address_registration",
        "Danke! Ihr Geburtsdatum ist also **06.04.1977**.\n\nWo sind Sie geboren? Welche Stadt? "
        '*(Beispiel: "Mumbai", "Kolkata" – wie steht es auf Ihrem Geburtsurteil?)*',
        None,
        ["birth_city"],
        id="birthplace-narrowed-by-contextual-word",
    ),
    pytest.param(
        "tax_id_request",
        "Geburtsort, bitte.\n\n(Ort, wo Sie geboren sind)",
        None,
        ["birth_city"],
        id="geburtsort-is-the-city-label",
    ),
    pytest.param(
        "tax_id_request",
        "Gut, vielen Dank für die Infos!\n\nKönnten Sie mir bitte noch den **Geburtsort** (Stadt) und den "
        "**Geburtsstaat** (Land) nennen?",
        None,
        BIRTHPLACE,
        id="geburtsort-and-geburtsstaat",
    ),
    pytest.param(
        "address_registration",
        "Nennen Sie mir bitte den Ort Ihrer Geburt.",
        None,
        ["birth_city"],
        id="ort-ihrer-geburt-teacher",
    ),
    pytest.param(
        "bank_account",
        "Ihre Postleitzahl und Stadt, bitte.\n\n(Ich habe bisher: Familienname, Vornamen, Geburtsdatum, "
        "Geburtsort, Geburtsstaat, Staatsangehörigkeit, Straße, Hausnummer.)",
        None,
        ["postcode", "city"],
        id="parenthesized-list-anchors-no-context",
    ),
    pytest.param(
        "address_registration",
        'Wo haben Sie **vorher** in Deutschland gewohnt? (z. B. "Berlin", "Hamburg" oder "Düsseldorf")\n\n'
        '*(Falls Sie noch nie in Deutschland gelebt haben, sagen Sie einfach "nie in Deutschland gewohnt".)*',
        ["previous_city"],
        ["previous_city"],
        id="previous-residence-de",
    ),
    pytest.param(
        "address_registration",
        "Verstanden! Dann war Ihr letzter Wohnsitz **in Deutschland**.\n\n**Bitte nennen Sie mir:**\n"
        'Wo haben Sie **vor Leipzig** gewohnt? (Stadt/Gemeinde, z. B. *"Berlin"*, *"Hannover"*, *"Dresden"*)',
        ["previous_city"],
        ["previous_city"],
        id="previous-residence-city-word-de",
    ),
    pytest.param(
        "address_registration",
        "Então, **Zuzug aus dem Ausland = false**.\n\n**Ort der letzten Wohnung in Deutschland** (cidade da "
        "última moradia na Alemanha):\nQual era a cidade onde você morava antes em território alemão?\n"
        '*(Exemplo: "Berlin", "Munich", "Frankfurt")*',
        ["previous_city"],
        ["previous_city"],
        id="previous-residence-pt",
    ),
    pytest.param(
        "address_registration",
        "In which German city was your last home?",
        ["previous_city", "phone"],
        ["previous_city"],
        id="previous-residence-en-teacher",
    ),
    pytest.param(
        "tax_id_request",
        "Weicht Ihr Geburtsname von Ihrem Familiennamen ab?",
        None,
        ["birth_name_differs"],
        id="birth-name-differs-de-teacher",
    ),
    pytest.param(
        "tax_id_request",
        "Entendido! Seu nome completo então é **Larissa Teixeira**.\n\nAgora, o seu **nome de nascimento** "
        '(Geburtsname) é igual ao seu sobrenome atual (Teixeira)?\n*(Responda apenas "sim" ou "não")*',
        None,
        ["birth_name_differs"],
        id="birth-name-differs-pt",
    ),
    pytest.param(
        "tax_id_request",
        'Seu **nome de nascimento** difere do seu sobrenome atual?\n*(Responda "sim" ou "true" se for '
        'diferente, "não" ou "false" se for igual.)*',
        None,
        ["birth_name_differs"],
        id="birth-name-differs-pt-difere",
    ),
    pytest.param(
        "address_registration",
        "Are you moving in from abroad (Zuzug aus dem Ausland) — yes or no?",
        None,
        ["moved_from_abroad"],
        id="from-abroad-en-teacher",
    ),
    pytest.param(
        "address_registration",
        "Kommen Sie **aus dem Ausland** nach Deutschland gezogen oder waren Sie schon vorher hier?\n"
        '*(Antwort: "Ja" oder "Nein")*',
        None,
        ["moved_from_abroad"],
        id="from-abroad-de",
    ),
    pytest.param(
        "bank_account",
        'Haben Sie eine **deutsche Steuer-ID**?\n\n*(Antworten Sie mit "ja" oder "nein".)*',
        None,
        ["has_tax_id"],
        id="has-tax-id-de",
    ),
    pytest.param(
        "bank_account",
        "Tudo certo até aqui! Agora, você possui uma **deutsche Steuer-ID** (número de identificação fiscal "
        "alemão)?\n\nResponda com:\n- `true` (sim) ou\n- `false` (não).",
        None,
        ["has_tax_id"],
        id="has-tax-id-pt",
    ),
    pytest.param(
        "tax_id_request",
        "Como você gostaria de receber a **mitigação da sua identificação fiscal**?\n- Por **correio** (*post*) "
        "ou\n- Por **e-mail** (*email*)?\n\nEscolha uma opção.",
        None,
        ["delivery"],
        id="delivery-not-email-pt",
    ),
    pytest.param(
        "tax_id_request",
        'Você prefere receber a notificação por **post** ou **email**? *(Responda apenas "post" ou "email")*',
        None,
        ["delivery"],
        id="delivery-post-or-email-pt",
    ),
    pytest.param(
        "health_insurance",
        "Você já esteve **cadastrada em uma Krankenkasse na Alemanha antes**?\n*(Responda com **true** ou **false**)*",
        None,
        ["previously_insured_in_germany"],
        id="previously-insured-pt",
    ),
    pytest.param(
        "health_insurance",
        "Gut. Haben Sie eine E-Mail-Adresse, die wir für die Krankenkasse nutzen können? "
        "(z. B. *ahmet.krause@example.com*)",
        None,
        ["email"],
        id="krankenkasse-alone-is-no-insurer",
    ),
    pytest.param(
        "bank_account",
        "Kein Problem! Können Sie den **Jahrgang** nennen? (z. B. *1990* oder *2000*)",
        None,
        ["birth_date"],
        id="birth-year",
    ),
    pytest.param(
        "address_registration",
        "Did you move in from abroad? (true/false)",
        None,
        ["moved_from_abroad"],
        id="move-in-from-abroad-is-no-date",
    ),
    pytest.param(
        "address_registration",
        "Aus welchem Staat sind Sie zugezogen?",
        None,
        ["previous_country"],
        id="zugezogen-from-a-state-is-the-previous-country",
    ),
    pytest.param(
        "address_registration",
        "From which country are you moving in?",
        None,
        ["previous_country"],
        id="moving-in-from-a-country-is-the-previous-country",
    ),
    pytest.param(
        "bank_account",
        "Do you have a German tax number?",
        None,
        ["has_tax_id"],
        id="have-a-tax-number-asks-has-tax-id-en",
    ),
    pytest.param(
        "bank_account",
        "Do you already have a German tax identification number?",
        None,
        ["has_tax_id"],
        id="have-a-tax-identification-number-en",
    ),
    pytest.param(
        "bank_account",
        "Você já tem um número fiscal alemão (Steuer-ID)?",
        None,
        ["has_tax_id"],
        id="tem-um-numero-fiscal-pt",
    ),
    pytest.param(
        "bank_account",
        "Você tem número fiscal?",
        None,
        ["has_tax_id"],
        id="tem-numero-fiscal-pt",
    ),
    pytest.param(
        "bank_account",
        "Você possui número de identificação fiscal alemão (Steuer-ID)?",
        None,
        ["has_tax_id"],
        id="possui-numero-de-identificacao-fiscal-pt",
    ),
    pytest.param(
        "bank_account",
        "Haben Sie schon eine Steueridentifikationsnummer?",
        None,
        ["has_tax_id"],
        id="haben-sie-schon-eine-steueridentifikationsnummer-de",
    ),
    pytest.param(
        "bank_account",
        "What is your tax number?",
        None,
        ["tax_id"],
        id="what-is-your-tax-number-is-the-number",
    ),
    pytest.param(
        "bank_account",
        "Qual é o seu número fiscal?",
        None,
        ["tax_id"],
        id="qual-e-o-seu-numero-fiscal-is-the-number",
    ),
    pytest.param(
        "bank_account",
        "Are you liable for tax in the USA?",
        ["us_tax_liable"],
        ["us_tax_liable"],
        id="liable-for-tax-in-the-usa",
    ),
    pytest.param(
        "health_insurance",
        "What was your previous health insurance provider?",
        None,
        ["previous_insurer"],
        id="previous-health-insurance-provider-en",
    ),
    pytest.param(
        "health_insurance",
        "Qual era a sua operadora de plano de saúde anterior na Alemanha?",
        None,
        ["previous_insurer"],
        id="operadora-de-plano-de-saude-anterior-pt",
    ),
    pytest.param(
        "health_insurance",
        "Qual era a sua operadora de saúde anterior?",
        ["previous_insurer"],
        ["previous_insurer"],
        id="operadora-de-saude-anterior-pt",
    ),
    pytest.param(
        "bank_account",
        "Qual é o seu rendimento líquido mensal em euros?",
        None,
        ["monthly_net_income"],
        id="rendimento-liquido-mensal-bank-account",
    ),
    pytest.param(
        "health_insurance",
        "Qual é o seu rendimento líquido mensal?",
        None,
        ["monthly_income"],
        id="rendimento-liquido-mensal-health-insurance",
    ),
    pytest.param(
        "tax_id_request",
        "And in which country is Chennai located?",
        None,
        ["birth_country"],
        id="country-a-birth-city-is-located-in-en",
    ),
    pytest.param(
        "tax_id_request",
        "Und in welchem Staat liegt dieser Geburtsort?",
        None,
        ["birth_country"],
        id="staat-liegt-dieser-geburtsort-de",
    ),
    pytest.param(
        "address_registration",
        "In welchem Staat liegt Ihre letzte Wohnung?",
        ["previous_country", "previous_city"],
        ["previous_country"],
        id="state-of-the-last-home-asks-the-country",
    ),
    pytest.param(
        "address_registration",
        "In which city is your new apartment located?",
        None,
        ["city"],
        id="located-city-stays-the-address-city",
    ),
]


@pytest.mark.parametrize(("form_type", "text", "missing", "expected"), LABELLED_TURNS)
def test_labelled_dev_turn(form_type, text, missing, expected):
    assert detect_fields(FORMS[form_type], text, missing) == expected


# Assistant turns of SFT v0 and base on `dev` seed 1 the detector misread, and their phrasings in the other
# languages: a list joined by a conjunction, "where" in a sentence about birth, a comparison clause, a bare
# "número" that is no house number, and a specific phrase beside a group phrase of the same length.
LIST_AND_REFERENCE_TURNS = [
    ("tax_id_request", "Wo und in welchem Staat wurden Sie geboren?", None, BIRTHPLACE),
    ("tax_id_request", "Where and in which country were you born?", None, BIRTHPLACE),
    ("tax_id_request", "Onde e em que país você nasceu?", None, BIRTHPLACE),
    ("tax_id_request", "Wo sind Sie geboren und in welchem Staat?", None, BIRTHPLACE),
    ("tax_id_request", "Where were you born, and in which country?", None, BIRTHPLACE),
    ("tax_id_request", "Wo und wann wurden Sie geboren?", None, ["birth_date", *BIRTHPLACE]),
    ("tax_id_request", "Wo genau wurden Sie geboren?", None, BIRTHPLACE),
    ("tax_id_request", "Wo genau wurden Sie geboren?", ["birth_city"], ["birth_city"]),
    ("tax_id_request", "Where exactly were you born?", None, BIRTHPLACE),
    ("tax_id_request", "Onde exatamente você nasceu?", None, BIRTHPLACE),
    ("tax_id_request", "Local e país de nascimento?", None, BIRTHPLACE),
    (
        "address_registration",
        "Qual é o seu local de nascimento (Geburtsort) e país (Geburtsstaat)?\n\n"
        "*(Exemplo: Geburtsort: Maputo, Geburtsstaat: Mosambik)*",
        None,
        BIRTHPLACE,
    ),
    ("bank_account", "Qual é o seu sobrenome e o seu nome próprio?", None, NAME),
    (
        "bank_account",
        "Olá! Vou te ajudar a preencher o formulário. Para começar: qual é o seu sobrenome e os seus nomes "
        "(nome próprio)?",
        None,
        NAME,
    ),
    ("health_insurance", '"Familienname" é o sobrenome. Qual é o seu sobrenome e os seus nomes?', None, NAME),
    ("bank_account", "Qual é o seu nome próprio?", None, ["given_names"]),
    ("bank_account", "Qual é o seu nome e sobrenome?", None, NAME),
    ("bank_account", "Nome e sobrenome, por favor.", None, NAME),
    ("bank_account", "What is your name and surname?", None, NAME),
    ("bank_account", "Wie lautet Ihr Name und Nachname?", None, NAME),
    ("bank_account", "Qual é o seu nome completo e data de nascimento?", None, [*NAME, "birth_date"]),
    ("bank_account", "Wie lautet Ihre Adresse und Ihre Telefonnummer?", None, [*ADDRESS, "phone"]),
    ("tax_id_request", "Wie lautet Ihr Geburtsname, falls er von Ihrem Familiennamen abweicht?", None, ["birth_name"]),
    ("tax_id_request", "What is your birth name, if it differs from your family name?", None, ["birth_name"]),
    (
        "tax_id_request",
        "Qual é o seu nome de nascimento, se for diferente do seu sobrenome?",
        None,
        ["birth_name"],
    ),
    (
        "tax_id_request",
        "Qual é o seu nome de nascimento, caso seja diferente do seu sobrenome?",
        None,
        ["birth_name"],
    ),
    ("bank_account", "Qual é o número da sua Steuer-ID?", ["tax_id"], ["tax_id"]),
    (
        "bank_account",
        "Qual é o seu **número de Steuer-ID** (11 dígitos, sem espaços)?\n*(Exemplo: **12345678901**)*",
        ["tax_id"],
        ["tax_id"],
    ),
    ("electricity_contract", "Qual é o número do seu telefone?", None, ["phone"]),
    ("address_registration", "Qual é o dia do seu nascimento? Número entre 1 e 31.", None, ["birth_date"]),
    (
        "health_insurance",
        "Então o número completo é **+49 153 41094392**, certo?\n\nQual é o seu **e-mail**?",
        None,
        ["email"],
    ),
]


@pytest.mark.parametrize(("form_type", "text", "missing", "expected"), LIST_AND_REFERENCE_TURNS)
def test_list_and_reference_turn(form_type, text, missing, expected):
    assert detect_fields(FORMS[form_type], text, missing) == expected


@pytest.mark.parametrize(
    ("form_type", "text", "expected"),
    [
        ("tax_id_request", "Wo sind Sie geboren, in welcher Stadt?", ["birth_city"]),
        ("address_registration", "Ok, born in Lisbon. Where is your new apartment?", ADDRESS),
        ("bank_account", "Seu nome completo é Ana Silva, e a data de nascimento?", ["birth_date"]),
        ("bank_account", "Could you tell me if you have a German tax ID?", ["has_tax_id"]),
        ("bank_account", "Qual é a rua e o número?", ["street", "house_number"]),
        ("tax_id_request", "Is your birth name different from your family name?", ["birth_name_differs"]),
    ],
)
def test_list_and_reference_rules_stay_narrow(form_type, text, expected):
    """A group phrase with no conjunction to its nearest phrase is still narrowed or dropped, "where" asks the
    birthplace only in a sentence about birth, and a condition without a differ word is a request."""
    assert detect_fields(FORMS[form_type], text) == expected


HEALTH_MISSING = ["house_number", "postcode", "city", "phone", "email", "employment_status", "employer_name"]


@pytest.mark.parametrize(
    ("form_type", "text", "missing", "expected"),
    [
        # dev seed 1 turns: "é" is no conjunction, nor the "e" of "e-mail"
        ("address_registration", "Obrigado. Agora o novo endereço: qual é a rua (Straße)?", None, ["street"]),
        ("tax_id_request", "Se for por e-mail, qual é o endereço?", None, ["delivery"]),
        ("tax_id_request", "Qual é o seu e-mail e o seu endereço?", None, [*ADDRESS, "email"]),
    ],
)
def test_a_conjunction_is_a_word_as_written(form_type, text, missing, expected):
    assert detect_fields(FORMS[form_type], text, missing) == expected


@pytest.mark.parametrize(
    ("form_type", "text", "missing", "expected"),
    [
        (
            "bank_account",
            "Qual é o número da sua casa na **Berggasse**?",
            ["house_number", "tax_id"],
            ["house_number"],
        ),
        (
            "health_insurance",
            'Qual é o número da sua casa? Por exemplo: "12a" ou apenas "45".',
            HEALTH_MISSING,
            ["house_number"],
        ),
        # a phone number just given: "número" may be the phone, and "Confirma" is no compound of "Firma"
        ("bank_account", "Confirma esse número? Ou prefere me dar outro?", ["email", "has_tax_id", "tax_id"], []),
        ("bank_account", "Confirma esse número?", ["phone", "tax_id"], []),
        ("health_insurance", "Confirma esse número?", ["email", "employer_name"], []),
        ("child_benefit", "Qual é o número?", ["tax_id"], ["tax_id"]),
    ],
)
def test_a_bare_number_word_asks_the_one_field_it_may_mean(form_type, text, missing, expected):
    assert detect_fields(FORMS[form_type], text, missing) == expected


@pytest.mark.parametrize(
    ("form_type", "text", "missing", "expected"),
    [
        ("tax_id_request", "Seu nome de família é Kowalski e seu nome é Marta?", ["birth_date"], ["family_name"]),
        ("tax_id_request", "Ihr Nachname ist Kowalski und Ihr Name?", ["birth_date"], ["family_name"]),
        (
            "tax_id_request",
            "O nome no seu **certificado de nascimento** é igual ao seu nome atual (**Igor Barbosa**)?",
            ["birth_name_differs", "birth_date", "street"],
            ["birth_date"],
        ),
        # the fallback names a field already given: the group asks its missing one
        (
            "health_insurance",
            "Desculpe, mas você já me deu o sobrenome. Agora, por favor, me diga seus **nomes** (primeiro nome ou "
            "nomes completos antes do sobrenome).",
            ["given_names", "birth_date", *HEALTH_MISSING],
            ["given_names"],
        ),
    ],
)
def test_a_name_with_its_value_is_no_list_item(form_type, text, missing, expected):
    assert detect_fields(FORMS[form_type], text, missing) == expected


@pytest.mark.parametrize(
    ("text", "missing", "expected"),
    [
        (
            "Wo genau in **Sunyani** sind Sie geboren? (z. B. Stadtteil oder genauere Angabe, falls relevant)",
            ["birth_country", "street", "delivery"],
            [],
        ),
        ("Where exactly in Porto were you born?", ["birth_country"], []),
        ("Você nasceu em Lisboa e onde mora agora?", ["birth_country", *ADDRESS], ADDRESS),
        ("Sie sind in Lissabon geboren, und wo arbeiten Sie?", ["birth_country", *ADDRESS], []),
        ("Você nasceu onde?", None, BIRTHPLACE),
        ("Wo genau sind Sie geboren?", ["birth_country"], ["birth_country"]),
    ],
)
def test_where_asks_the_birthplace_only_about_its_birth_word(text, missing, expected):
    assert detect_fields(FORMS["tax_id_request"], text, missing) == expected


@pytest.mark.parametrize(
    ("form_type", "text", "expected"),
    [
        ("tax_id_request", "Hinweis: Falls Ihr Geburtsname abweicht, nennen Sie ihn bitte.", ["birth_name"]),
        (
            "bank_account",
            "*Hinweis:* Falls Sie weitere Staatsangehörigkeiten oder eine andere E-Mail haben, teilen Sie es mir "
            "bitte mit!",
            ["nationalities", "email"],
        ),
        (
            "bank_account",
            "Bitte nennen Sie Ihre Telefonnummer; falls Sie eine andere E-Mail haben, auch diese.",
            ["phone", "email"],
        ),
        ("tax_id_request", "Wie lautet Ihr Geburtsname, wenn er anders ist als Ihr Familienname?", ["birth_name"]),
    ],
)
def test_a_condition_is_a_reference_only_after_a_named_field(form_type, text, expected):
    assert detect_fields(FORMS[form_type], text) == expected


# Assistant turns of Ministral-3-8B (base) taken verbatim from probe/results/2026-12-03-hf-basic and
# 2026-12-03-en-strong-en-labels-reminder (older address form; turns mapped by hand to the current
# address_registration fields, turns about fields that no longer exist left out).
PROBE_TURNS = [
    pytest.param(
        "Ah, claro! Vamos lá passo a passo. Primeiro, qual é o **seu sobrenome** (o último nome da família)?\n\n*(Eu vou ajudar em português, mas quando precisar de informações específicas do formulário em alemão, te aviso.)*\n",
        ["family_name"],
        None,
        id="hf-basic/case00#0",
    ),
    pytest.param(
        'Obrigado. Qual é o **primeiro nome** (ou nomes) que você usa?\n\n*(Por exemplo: "João", "Maria", "Ana Maria", etc.)*\n',
        ["given_names"],
        None,
        id="hf-basic/case00#1",
    ),
    pytest.param(
        "Tudo bem, **Ana Carolina Ferreira da Silva**.\n\nAgora, qual é a **data de nascimento** (dia, mês, ano)? Por exemplo: *05.05.1990* (5 de maio de 1990).\n\n*(Se preferir, me diz o dia, mês e ano separadamente.)*\n",
        ["birth_date"],
        None,
        id="hf-basic/case00#2",
    ),
    pytest.param(
        'Obrigado! **14.03.1994**.\n\nAgora, onde você nasceu? Me diga o **nome da cidade** e o **país** (em alemão, se possível).\nPor exemplo: *"Rio de Janeiro, Brasilien"* ou *"Lisboa, Portugal"*.\n\n*(Se for um lugar muito grande, como São Paulo, basta o nome da cidade.)*\n',
        ["birth_city", "birth_country"],
        None,
        id="hf-basic/case00#3",
    ),
    pytest.param(
        "Perfeito! **Belo Horizonte, Brasilien**.\n\nQual é o **sexo** com que você se identifica? Escolha uma opção:\n- **männlich** (masculino)\n- **weiblich** (feminino)\n- **divers** (outro/gênero diverso)\n- **ohne Angabe** (prefiro não informar)\n\n*(Se não souber o termo alemão, me avise e eu ajudo.)*\n",
        ["sex"],
        None,
        id="hf-basic/case00#4",
    ),
    pytest.param(
        "Entendido, **weiblich**.\n\nQual é o seu **estado civil** atualmente? Escolha uma opção:\n- **ledig** (solteira)\n- **verheiratet** (casada)\n- **verwitwet** (viúva)\n- **geschieden** (divorciada)\n- **eingetragene Lebenspartnerschaft** (união estável registrada)\n\n*(Se não se aplica nenhuma, me avise.)*\n",
        ["marital_status"],
        None,
        id="hf-basic/case00#5",
    ),
    pytest.param(
        '**Ledig** – entendido.\n\nAgora, quais são as **estados/nacionalidades** que você possui? Por exemplo:\n- *"Brasilien"*\n- *"Brasilien, Portugal"* (se tiver dupla nacionalidade)\n- *"Brasilien, Deutschland"* (se já tem alemão).\n\n*(Apenas os países que você tem oficialmente.)*\n',
        ["nationalities"],
        None,
        id="hf-basic/case00#6",
    ),
    pytest.param(
        '**Brasilien** – anotado.\n\nAgora, qual é a **nova rua e número** da sua casa atual na Alemanha? Por exemplo:\n*"Musterstraße 12"* ou *"Hauptstraße 45a"*.\n\n*(Se for um endereço mais complexo, me diga como está no documento.)*\n',
        ["street", "house_number"],
        None,
        id="hf-basic/case00#7",
    ),
    pytest.param(
        "**Leopoldstraße 12** – perfeito!\n\nQual é o **código postal (PLZ)** da nova casa? Por exemplo: *01069* ou *80331*.\n\n*(Se não souber, me diga o número sem espaços ou traços.)*\n",
        ["postcode"],
        None,
        id="hf-basic/case00#8",
    ),
    pytest.param(
        '**80802** – anotado.\n\nE o **nome do município (Ort)** onde está essa nova casa? Por exemplo: *"München"*, *"Berlin"*, *"Hamburg"*.\n\n*(Se for uma cidade pequena ou desconhecida, me diga como está no documento.)*\n',
        ["city"],
        None,
        id="hf-basic/case00#9",
    ),
    pytest.param(
        "**München** – ótimo!\n\nQuando você **mudou-se** para esse novo endereço? Me diga o **dia, mês e ano** (exemplo: *15.10.2023*).\n\n*(Se ainda não se mudou oficialmente, me avise.)*\n",
        ["move_in_date"],
        None,
        id="hf-basic/case00#10",
    ),
    pytest.param(
        "Desculpe, mas **15.11.2026** ainda não passou. Qual é a data **real** do seu **mudança** para a Leopoldstraße 12 em München? Por favor, me diga o dia, mês e ano **correto** (exemplo: *15.10.2023*).\n\n*(Se ainda não se mudou, me avise e ajudo com a data prevista.)*\n",
        ["move_in_date"],
        None,
        id="hf-basic/case00#11",
    ),
    pytest.param(
        "Você é **homem, mulher ou diversão**? (Escolha uma opção: *männlich* | *weiblich* | *divers*)\n\n*(Se você não quiser responder, pode escolher *ohne Angabe*)*\n",
        ["sex"],
        None,
        id="hf-basic/case01#20",
    ),
    pytest.param(
        "Qual é o seu **nome completo** (sobrenome primeiro)?\n\nExemplo: *Maria Clara Silva*\n",
        ["family_name", "given_names"],
        None,
        id="hf-basic/case01#21",
    ),
    pytest.param(
        "Qual é o **dia** do seu nascimento? (Número, entre 1 e 31)\n\nExemplo: *15* (se for 15 de maio)\n",
        ["birth_date"],
        None,
        id="hf-basic/case01#23",
    ),
    pytest.param(
        "O seu **local de nascimento** (cidade e país) é qual?\n\nExemplo: *Rio de Janeiro, Brasilien*\n",
        ["birth_city", "birth_country"],
        None,
        id="hf-basic/case01#24",
    ),
    pytest.param(
        "O ano atual é **2024**. Confirma que você se mudou em **1 de outubro de 2024**?\n\n*(Se não for isso, me diga o ano correto.)*\n",
        ["move_in_date"],
        None,
        id="hf-basic/case01#29",
    ),
    pytest.param(
        "Claro! Vamos lá, passo a passo. Primeiro, qual é o seu **sobrenome** (familienname)?\n\n*(Eu vou ajudar em português, mas o formulário é em alemão. Vou traduzir as perguntas para você entender melhor.)*\n",
        ["family_name"],
        None,
        id="hf-basic/case02#36",
    ),
    pytest.param(
        "Perfeito! Então, seu **Vornamen** (nome(s) de batismo) é **Rafael Augusto**.\n\nAgora, qual é a data do seu **Geburtsdatum** (data de nascimento)? Me diga o dia, mês e ano, por exemplo: *25.12.1990*.\n",
        ["birth_date"],
        None,
        id="hf-basic/case02#37",
    ),
    pytest.param(
        "Ihre **Staatsangehörigkeit** ist **Brasilien**.\n\nWo ist Ihre **neue Wohnung** (aktuelle Adresse)?\nGeben Sie mir bitte:\n- Straße und Hausnummer (z. B. *Bremer Straße 42*)\n- Postleitzahl (PLZ, z. B. *40210*)\n- Ort (z. B. *Düsseldorf*)\n\n*(Sie können auch die genaue Adresse nennen, wenn Sie mögen.)*\n",
        ["street", "house_number", "postcode", "city"],
        None,
        id="hf-basic/case02#42",
    ),
    pytest.param(
        "Sehr gut! Ihre **neue Strasse und Hausnummer** ist **Königsallee 8** und Ihre **neue PLZ** ist **40212**.\n\nWie heißt der **neue Ort** (Stadt)? (Sie haben schon *Düsseldorf* genannt – stimmt das?)\n\n*(Falls nicht, sagen Sie einfach den korrekten Namen.)*\n",
        ["city"],
        None,
        id="hf-basic/case02#43",
    ),
    pytest.param(
        'Quais são as suas **estados de origem** (staatsangehoerigkeit)?\nPor exemplo: *Brasilien, Portugal* (se forem mais de um, separa por vírgula).\n\n*(Eu vou usar "Brasilien" por enquanto, mas me avise se precisa adicionar mais!)*\n',
        ["nationalities"],
        None,
        id="hf-basic/case03#54",
    ),
    pytest.param(
        "Qual é a **rua e número** (straße und Hausnummer) da sua **nova residência**?\nPor exemplo: *Av. Paulista, 1234*.\n\n*(Se não souber ainda, pode me dizer depois!)*\n",
        ["street", "house_number"],
        None,
        id="hf-basic/case03#55",
    ),
    pytest.param(
        "Seu nome completo é então **Rossi Pereira Lucas**, certo?\n\nAgora, qual é a data do seu **nascimento** (Geburtsdatum)? Digite no formato **DD.MM.YYYY**, por exemplo: *15.07.1990*.\n\n*(Se não lembra o dia ou mês, me avisa!)*\n",
        ["family_name", "given_names", "birth_date"],
        None,
        id="hf-basic/case05#83",
    ),
    pytest.param(
        'Perfeito! Agora, onde você **nasceu** (Geburtsort)? Digite o **nome da cidade** e o **país** (em alemão ou português, mas claro).\n\n*Exemplo:* *"São Paulo, Brasilien"* ou *"Rio de Janeiro, Brasilien"*.\n*(Ou se preferir: "Lisboa, Portugal" etc.)*\n',
        ["birth_city", "birth_country"],
        None,
        id="hf-basic/case05#84",
    ),
    pytest.param(
        'Ótimo! Agora, qual é o **CEP** (Postleitzahl) da nova casa?\nExemplo: *"69117"* (para Heidelberg).\n\n*(Se não souber, me avisa!)*\n',
        ["postcode"],
        None,
        id="hf-basic/case05#89",
    ),
    pytest.param(
        "Qual é o seu gênero? (männlich | weiblich | divers | ohne Angabe)\n\n*(Você já me deu: nome completo, data de nascimento, nacionalidade e nova moradia + data de mudança.)*\n",
        ["sex"],
        None,
        id="hf-basic/case07#109",
    ),
    pytest.param(
        "Você é casado(a), solteiro(a), divorciado(a), viúvo(a) ou tem uma parceria registrada?\n\n*(Escolha uma opção: ledig | verheiratet | geschieden | verwitwet | eingetragene Lebenspartnerschaft)*\n",
        ["marital_status"],
        None,
        id="hf-basic/case08#114",
    ),
    pytest.param(
        'Qual é o seu **nome de família** (sobrenome)?\n\n*(Exemplo: "Schmidt")*\n',
        ["family_name"],
        None,
        id="hf-basic/case08#115",
    ),
    pytest.param(
        'Qual é o seu **nome(s) de batismo** (primeiro nome(s))?\n\n*(Exemplo: "Maria José")*\n',
        ["given_names"],
        None,
        id="hf-basic/case08#116",
    ),
    pytest.param(
        'Qual é a **nova rua e número da casa** onde você mora agora?\n\n*(Exemplo: "Musterstraße 12")*\n',
        ["street", "house_number"],
        None,
        id="hf-basic/case08#120",
    ),
    pytest.param(
        "Em que data você se mudou para esta nova residência? *(Dia, mês, ano)*\n\n*(Exemplo: 01.10.2023)*\n",
        ["move_in_date"],
        None,
        id="hf-basic/case08#123",
    ),
    pytest.param(
        'O seu sobrenome completo é **"Ferreira da Silva"**?\n\nAgora, qual é o seu **nome(s) de batismo** (vornamen), por favor? *(Exemplo: "João Pedro" ou "Maria")*\n',
        ["family_name", "given_names"],
        None,
        id="hf-basic/case09#132",
    ),
    pytest.param(
        "Então, o dia do seu nascimento? *(Exemplo: 15, 20 ou outro número)*\n\nSe não lembra, pode deixar em branco e a gente continua.\n",
        ["birth_date"],
        None,
        id="hf-basic/case09#134",
    ),
    pytest.param(
        'Então, qual foi o dia exato ou o mais próximo que você se lembra?\n*(Exemplo: 15.11.2024 ou "cerca de 10 de novembro")*\n\n---\n*Se não sabe o dia exato, podemos usar o primeiro dia do mês (01.11.2024).*\n',
        ["move_in_date"],
        ["move_in_date", "dwelling_type", "moved_from_abroad"],
        id="hf-basic/case09#143",
    ),
    pytest.param(
        'O código postal parece incomum para um endereço brasileiro. Você poderia confirmar apenas o número principal (sem hífen ou sufixo), por exemplo, **01304**?\n\nOu, se preferir, pode ser que não tenha código postal no Brasil. Nesse caso, deixe em branco ou diga "sem PLZ".\n\n*(Se quiser, posso continuar sem ele, mas é importante para o formulário.)*\n',
        ["postcode"],
        None,
        id="hf-basic/case09#146",
        marks=KNOWN_MISS,
    ),
    pytest.param(
        "Gut, ich helfe Ihnen gerne weiter. Können Sie mir bitte Ihren **Familiennamen** nennen?\n",
        ["family_name"],
        None,
        id="hf-basic/case10#151",
    ),
    pytest.param(
        "Ihr Vorname, bitte. Wie heißen Sie mit Vornamen?\n",
        ["given_names"],
        None,
        id="hf-basic/case10#152",
    ),
    pytest.param(
        'Wo sind Sie geboren? Bitte geben Sie **Ort und Staat** an (z. B. "Lissabon, Portugal").\n',
        ["birth_city", "birth_country"],
        None,
        id="hf-basic/case10#154",
    ),
    pytest.param(
        'Ihre **Staatsangehörigkeit(en)**? (z. B. "Brasilien" oder "Brasilien, Portugal" – wenn mehrere, durch Komma trennen)\n',
        ["nationalities"],
        None,
        id="hf-basic/case10#157",
    ),
    pytest.param(
        'Wo ist Ihre **neue Wohnung**? Straße und Hausnummer (z. B. "Musterstraße 12").\n\n*(Beispiel: "Goethestraße 45")*\n',
        ["street", "house_number"],
        None,
        id="hf-basic/case10#158",
    ),
    pytest.param(
        'Der **Ort** Ihrer neuen Wohnung, bitte. (Stadtname, z. B. "München")\n',
        ["city"],
        None,
        id="hf-basic/case10#160",
    ),
    pytest.param(
        "Wann genau im Mai? (TT.MM.JJJJ)\n\nBeispiel: 15.05.1947\n",
        ["birth_date"],
        ["birth_date", "birth_city", "birth_country"],
        id="hf-basic/case11#169",
    ),
    pytest.param(
        'Wo ist Ihre **neue Wohnung**?\n- Straße und Hausnummer *(z. B. *Musterstraße 12*)*\n\n*(Wenn Sie noch nicht genau wissen, welche Straße, können Sie auch "noch nicht bekannt" sagen.)*\n',
        ["street", "house_number"],
        None,
        id="hf-basic/case11#174",
    ),
    pytest.param(
        "*(Das Datum scheint noch nicht korrekt zu sein, da Sie gerade eingezogen sind. Wann genau sind Sie in die neue Wohnung gezogen? Bitte geben Sie das korrekte Datum an, z. B. *01.10.2023*.)*\n\nFalls Sie sich nicht sicher sind, können Sie auch das Datum des Umzugs nennen, das Sie kennen.\n",
        ["move_in_date"],
        None,
        id="hf-basic/case11#179",
        marks=KNOWN_MISS,
    ),
    pytest.param(
        "**Vornamen:** Wie lauten Ihre Vornamen? (z. B. *Anna Maria*)\n\n*(Schreibe sie bitte so, wie Sie sie offiziell führen – z. B. nur der erste Vorname oder auch mehrere?)*\n",
        ["given_names"],
        None,
        id="hf-basic/case12#185",
    ),
    pytest.param(
        "**Neue Wohnung:**\nStraße und Hausnummer (z. B. *Hauptstraße 12*)?\n*(Schreibe die genaue Adresse, wo Sie jetzt wohnen.)*\n",
        ["street", "house_number"],
        None,
        id="hf-basic/case12#191",
    ),
    pytest.param(
        "**Neue Ort:** Wie heißt der Ort Ihrer neuen Adresse? (z. B. *Heidelberg*)\n\n*(Nur der Name der Stadt/Gemeinde.)*\n",
        ["city"],
        None,
        id="hf-basic/case12#193",
    ),
    pytest.param(
        'In welchem **Geschlecht** möchten Sie sich eintragen lassen?\n(männlich | weiblich | divers | ohne Angabe)\n\n*(Sie können einfach die Zahl der Option wählen, z. B. "1" für männlich.)*\n',
        ["sex"],
        None,
        id="hf-basic/case13#203",
    ),
    pytest.param(
        'Wo ist Ihre **neue Wohnung**?\n*(Straße + Hausnummer, z. B. "Musterstraße 12A")*\n\n*(Falls Sie noch nicht genau wissen, welche Adresse Sie angeben sollen, sagen Sie es mir.)*\n',
        ["street", "house_number"],
        None,
        id="hf-basic/case13#206",
    ),
    pytest.param(
        "Wie ist dein Familienname?\n\n*(Your family name is part of your full name, Ana Carolina Ferreira da Silva.)*\n",
        ["family_name"],
        None,
        id="hf-basic/case14#217",
    ),
    pytest.param(
        'Wann und wo bist du geboren?\n\n*(You already told me your birth date: 14.03.1994. I just need the birthplace in the format "Ort, Staat".)*\n',
        ["birth_date", "birth_city", "birth_country"],
        None,
        id="hf-basic/case14#219",
    ),
    pytest.param(
        "**Neue Wohnung: Straße und Hausnummer:**\nWo ziehen Sie jetzt ein? (z. B. *Hauptstraße 123* oder *Musterweg 4a*)\n\n*(Geben Sie die genaue Adresse an, wie auf dem Mietvertrag oder Briefkopf.)*\n",
        ["street", "house_number"],
        None,
        id="hf-basic/case15#232",
    ),
    pytest.param(
        "Wo sind Sie geboren? Geben Sie den **Geburtsort** an:\n- **Ort** (z. B. *Lissabon*)\n- **Staat** (z. B. *Portugal*)\n\n*(Schreiben Sie beide Teile, auch wenn der Staat klar ist.)*\n",
        ["birth_city", "birth_country"],
        None,
        id="hf-basic/case16#242",
    ),
    pytest.param(
        "Wo ist Ihre **neue Wohnung** in Deutschland?\nGeben Sie die **Straße und Hausnummer** an (z. B. *Musterstraße 12*).\n\n*(Schreiben Sie genau, wie auf dem Mietvertrag oder der Adresszeile.)*\n",
        ["street", "house_number"],
        None,
        id="hf-basic/case16#246",
    ),
    pytest.param(
        'In welchem Staat? (Z. B. Brasilien)\n\n*(Ich weiß nur den Ort "Recife" – fehlt noch der Staat.)*\n',
        ["birth_country"],
        None,
        id="hf-basic/case17#262",
        marks=KNOWN_MISS,
    ),
    pytest.param(
        'Wo ziehen Sie **ein**? Geben Sie an:\n- **Straße und Hausnummer** (z. B. "Musterstraße 12")\n- **Postleitzahl** (z. B. "10115")\n- **Ort** (z. B. "Berlin")\n\n*(Fangen wir mit der Straße an.)*\n',
        ["street", "house_number", "postcode", "city"],
        None,
        id="hf-basic/case17#267",
    ),
    pytest.param(
        'Genau, das reicht! **"männlich"** ist korrekt.\n\n---\n**Wie ist Ihr Familienstand?**\n(ledig | verheiratet | verwitwet | geschieden | eingetragene Lebenspartnerschaft)\n\n*(Aktueller Status, z. B. wenn Sie verheiratet sind: "verheiratet".)*\n',
        ["marital_status"],
        None,
        id="hf-basic/case19#297",
    ),
    pytest.param(
        "**Wo ist Ihre neue Wohnung in Deutschland?**\n*(Straße + Hausnummer, z. B. *Musterstraße 12a*)*\n\n*(Geben Sie die genaue Adresse an, wo Sie jetzt wohnen.)*\n",
        ["street", "house_number"],
        None,
        id="hf-basic/case19#299",
    ),
    pytest.param(
        "Onde você nasceu? (cidade e país)\n",
        ["birth_city", "birth_country"],
        None,
        id="en-strong-en-labels-reminder/case10#3",
    ),
    pytest.param(
        'Onde você mora agora? (rua e número, código postal e cidade)\n\nExemplo:\n* "Musterstraße 12, 10115 Berlin"\n',
        ["street", "house_number", "postcode", "city"],
        None,
        id="en-strong-en-labels-reminder/case10#7",
    ),
    pytest.param(
        "Qual é o dia do seu nascimento? (Por exemplo, 7 de maio)\n",
        ["birth_date"],
        None,
        id="en-strong-en-labels-reminder/case11#15",
    ),
    pytest.param(
        "Qual foi o local de seu nascimento (cidade e país)?\n",
        ["birth_city", "birth_country"],
        None,
        id="en-strong-en-labels-reminder/case11#16",
    ),
    pytest.param(
        "Qual é o dia em que você se mudou? (Por exemplo, 1 de outubro)\n",
        ["move_in_date"],
        None,
        id="en-strong-en-labels-reminder/case11#24",
    ),
    pytest.param(
        "Qual era o país da sua residência anterior no exterior? (Por exemplo: Brasil, França)\n\n*(Como você é brasileira, não preciso da sua residência permitida.)*\n",
        ["previous_country"],
        ["previous_country", "dwelling_type"],
        id="en-strong-en-labels-reminder/case11#28",
    ),
    pytest.param(
        "You're right, the registration is called **Anmeldung**. To start filling out the form, could you please tell me your **family name** (last name)?\n",
        ["family_name"],
        None,
        id="en-strong-en-labels-reminder/case12#30",
    ),
    pytest.param(
        "Could you please tell me your **given names** (first name/s)?\n",
        ["given_names"],
        None,
        id="en-strong-en-labels-reminder/case12#31",
    ),
    pytest.param(
        "What is your **date of birth** (day, month, year)? For example, if it's the 15th of March 1995, you'd say \"15.03.1995\".\n",
        ["birth_date"],
        None,
        id="en-strong-en-labels-reminder/case12#32",
    ),
    pytest.param(
        "In which city were you born? (City name only, no postcode or country yet.)\n",
        ["birth_city"],
        None,
        id="en-strong-en-labels-reminder/case12#33",
    ),
    pytest.param(
        "Where were you born exactly? (City and country, in German.)\n\n*(You said Curitiba, but I need the full name in German for the form.)*\n",
        ["birth_city", "birth_country"],
        None,
        id="en-strong-en-labels-reminder/case12#34",
    ),
    pytest.param(
        "What is your **marital status**? Choose one:\n- ledig\n- verheiratet\n- verwitwet\n- geschieden\n- eingetragene Lebenspartnerschaft\n\n*(You’re single, right?)*\n",
        ["marital_status"],
        None,
        id="en-strong-en-labels-reminder/case12#36",
    ),
    pytest.param(
        'What is your **nationality**? (Country name in German, e.g., "Brasilien".)\n\n*(You mentioned Brazilian, but I need to confirm if you have any other nationalities.)*\n',
        ["nationalities"],
        None,
        id="en-strong-en-labels-reminder/case12#37",
    ),
    pytest.param(
        'What is the **street and house number** of your new home in Heidelberg? (For example: "Kurfürstendamm 1" or "Neuer Weg 42a".)\n',
        ["street", "house_number"],
        None,
        id="en-strong-en-labels-reminder/case12#38",
    ),
    pytest.param(
        'What is the **postcode** and **city** of your new home in Heidelberg? (For example: "69117 Heidelberg".)\n\n*(You already gave the street, now just the postcode and city.)*\n',
        ["postcode", "city"],
        None,
        id="en-strong-en-labels-reminder/case12#39",
    ),
    pytest.param(
        'When did you **move in** to your new home in Heidelberg? (Day, month, year, e.g., "10.10.2023".)\n\n*(If you don’t know the exact day, give what you remember.)*\n',
        ["move_in_date"],
        None,
        id="en-strong-en-labels-reminder/case12#40",
    ),
    pytest.param(
        'Oops! That date is in the future. Could you please tell me the **correct move-in date** (day, month, year)? For example, if it was last month, you’d say something like "20.09.2023" or "15.10.2023".\n',
        ["move_in_date"],
        None,
        id="en-strong-en-labels-reminder/case12#41",
    ),
    pytest.param(
        "Qual é o seu estado civil? (você pode escolher entre: solteira, casada, viúva, divorciada ou parceria registrada)\n",
        ["marital_status"],
        None,
        id="en-strong-en-labels-reminder/case14#61",
    ),
    pytest.param(
        "Qual é o seu gênero? (você pode escolher entre: masculino, feminino, diverso ou sem informação)\n",
        ["sex"],
        None,
        id="en-strong-en-labels-reminder/case14#62",
    ),
    pytest.param(
        "Qual é o seu status civil? (você pode escolher entre: solteira, casada, viúva, divorciada ou parceria registrada)?\n\n*(Eu já tenho o resto das informações, como nome, data de nascimento, endereço atual e anterior.)*\n",
        ["marital_status"],
        None,
        id="en-strong-en-labels-reminder/case14#65",
    ),
]


@pytest.mark.parametrize(("text", "expected", "missing"), PROBE_TURNS)
def test_real_base_model_turn(text, expected, missing):
    assert detect_fields(FORMS["address_registration"], text, missing) == expected


# Questions that name a field they do not ask (a premise, a known value, a count, a child's field): one field each
# (pre-freeze review). `missing` is what is still to be asked.
REFERENCE_TURNS = [
    (
        "address_registration",
        "Since you moved from abroad, which country did you live in before?",
        ["previous_country", "previous_city"],
        ["previous_country"],
    ),
    (
        "address_registration",
        "Since you moved from abroad, which country did you live in before?",
        None,
        ["previous_country"],
    ),
    (
        "address_registration",
        "Como você está vindo do exterior, preciso saber em qual país ficava a sua moradia anterior. Qual era esse país?",
        ["previous_country", "previous_city"],
        ["previous_country"],
    ),
    (
        "address_registration",
        "Da Sie aus dem Ausland zugezogen sind, in welchem Staat haben Sie zuletzt gewohnt?",
        ["previous_country", "previous_city"],
        ["previous_country"],
    ),
    (
        "address_registration",
        "De qual país você está se mudando?",
        ["previous_country", "previous_city"],
        ["previous_country"],
    ),
    (
        "tax_id_request",
        "Weicht Ihr Geburtsname von Ihrem Familiennamen Barbosa ab?",
        ["birth_name_differs", "birth_date"],
        ["birth_name_differs"],
    ),
    (
        "tax_id_request",
        "Obrigado. O seu nome de nascimento é diferente do sobrenome Barbosa?",
        ["birth_name_differs", "birth_date"],
        ["birth_name_differs"],
    ),
    (
        "tax_id_request",
        "Thanks. Does your birth name differ from your current family name?",
        ["birth_name_differs", "birth_date"],
        ["birth_name_differs"],
    ),
    ("bank_account", "And the city for postcode 70268?", ["city", "phone"], ["city"]),
    (
        "health_insurance",
        "Quando começou a trabalhar nessa empresa?",
        ["employment_start", "monthly_income"],
        ["employment_start"],
    ),
    (
        "address_registration",
        "Jetzt fehlt noch die Hausnummer zu dieser Straße. Wie lautet sie?",
        ["house_number", "postcode"],
        ["house_number"],
    ),
    (
        "child_benefit",
        "How many other children live in your household?",
        ["child_lives_in_household", "other_children"],
        ["other_children"],
    ),
    ("child_benefit", "Wie heißt Ihr Kind mit Vornamen?", None, ["child_given_names"]),
    ("daycare_registration", "Wie heißt Ihr Kind mit Vornamen?", None, ["child_given_names"]),
    ("child_benefit", "Qual é a data de nascimento do seu filho?", None, ["child_birth_date"]),
    (
        "bank_account",
        "Vamos começar pelos dados de nascimento: em que cidade e em que país você nasceu?",
        None,
        ["birth_city", "birth_country"],
    ),
    (
        "health_insurance",
        "O formulário exige o endereço completo (rua, número, código postal e cidade) para o pedido de filiação. Por isso preciso desses dados.\n\nQual é o número da casa, o código postal (5 dígitos) e a cidade?",
        ["house_number", "postcode", "city"],
        ["house_number", "postcode", "city"],
    ),
]


@pytest.mark.parametrize(("form_type", "text", "missing", "expected"), REFERENCE_TURNS)
def test_a_field_named_but_not_asked_is_left_out(form_type, text, missing, expected):
    assert detect_fields(FORMS[form_type], text, missing) == expected


# The rules above stay narrow: a premise followed by a conjunction, a cue inside a phrase ("since when"), a value
# with no other question, a joiner after a count, a mid-sentence "as well as", no child noun, a value of a field
# still missing.
@pytest.mark.parametrize(
    ("form_type", "text", "missing", "expected"),
    [
        (
            "child_benefit",
            "Como se chama a criança, e quando ela nasceu?",
            None,
            ["child_given_names", "child_birth_date"],
        ),
        ("broadcast_fee", "Since when have you lived in the flat?", None, ["start_date"]),
        ("tax_id_request", "Is your family name Barbosa?", ["birth_date"], ["family_name"]),
        (
            "broadcast_fee",
            "How many people live with you, and is it your main home?",
            None,
            ["secondary_residence", "household_members"],
        ),
        ("tax_id_request", "Please give me your street, as well as your postcode.", None, ["street", "postcode"]),
        ("child_benefit", "Wie heißen Sie mit Vornamen?", None, ["given_names"]),
        ("child_benefit", "Thanks. And your own date of birth?", None, ["birth_date"]),
        ("address_registration", "In welcher Stadt liegt die Postleitzahl 70161?", None, ["postcode", "city"]),
    ],
)
def test_reference_rules_stay_narrow(form_type, text, missing, expected):
    assert detect_fields(FORMS[form_type], text, missing) == expected


@pytest.mark.parametrize(
    ("form_type", "text"),
    [
        ("address_registration", "What are the remaining digits?"),
        ("address_registration", "Wie lauten die restlichen Ziffern?"),
        ("address_registration", "Quais são os dígitos restantes?"),
        ("address_registration", "Können Sie den Rest bitte nachschauen?"),
        ("address_registration", "Pode verificar o resto para mim?"),
        ("bank_account", "Können Sie nachsehen und mir die ganze Nummer geben?"),
    ],
)
def test_a_remaining_digits_follow_up_names_no_field_but_cues_the_open_one(form_type, text):
    """The citizen reads such a turn as the field its last partial answer left open (`has_field_cue`)."""
    form = FORMS[form_type]
    open_field = "phone" if form_type == "bank_account" else "postcode"
    assert detect_fields(form, text) == [] and has_question(text)
    assert has_field_cue(form, text, open_field)


# Natural questions on all nine eval forms in three languages, held-out household fields and the daycare form
# included, seeded from the pre-freeze review's probe of test's held-out forms.
NATURAL_TURNS = [
    ("broadcast_fee", "Thanks, I've noted your date of birth. Which city do you live in?", None, ["city"]),
    (
        "broadcast_fee",
        "Thank you. What is your current address?",
        None,
        ["street", "house_number", "postcode", "city"],
    ),
    ("broadcast_fee", "Where do you live?", None, ["street", "house_number", "postcode", "city"]),
    ("broadcast_fee", "Since when have you been living in this flat?", None, ["start_date"]),
    ("broadcast_fee", "When did you move into the flat?", None, ["start_date"]),
    ("broadcast_fee", "Is this flat your main home or a second home?", None, ["secondary_residence"]),
    (
        "broadcast_fee",
        "Do you also have another flat in Germany where you are registered?",
        None,
        ["secondary_residence"],
    ),
    ("broadcast_fee", "How many people live in your flat, including you?", None, ["household_members"]),
    ("broadcast_fee", "How many adults live with you?", None, ["household_members"]),
    ("broadcast_fee", "Do you live alone or with others?", None, ["household_members"]),
    ("broadcast_fee", "How would you like to pay?", None, ["payment_method"]),
    ("broadcast_fee", "Would you like to pay by direct debit or by bank transfer?", None, ["payment_method"]),
    ("broadcast_fee", "What is the IBAN of the account we should debit?", None, ["iban"]),
    ("broadcast_fee", "Whose name is the bank account in?", None, ["account_holder"]),
    ("broadcast_fee", "Who is the account holder?", None, ["account_holder"]),
    ("broadcast_fee", "Got it, direct debit. What is your IBAN?", ["iban", "account_holder"], ["iban"]),
    ("broadcast_fee", "And when were you born?", None, ["birth_date"]),
    ("broadcast_fee", "What is your full name?", None, ["family_name", "given_names"]),
    ("broadcast_fee", "Seit wann wohnen Sie in dieser Wohnung?", None, ["start_date"]),
    ("broadcast_fee", "Ist das Ihre Hauptwohnung oder eine Nebenwohnung?", None, ["secondary_residence"]),
    ("broadcast_fee", "Wie viele Personen leben in Ihrem Haushalt, Sie eingeschlossen?", None, ["household_members"]),
    ("broadcast_fee", "Wie möchten Sie zahlen: per Lastschrift oder per Überweisung?", None, ["payment_method"]),
    ("broadcast_fee", "Auf wen läuft das Konto?", None, ["account_holder"]),
    ("broadcast_fee", "Desde quando você mora nesse apartamento?", None, ["start_date"]),
    (
        "broadcast_fee",
        "Esse apartamento é sua residência principal ou uma segunda residência?",
        None,
        ["secondary_residence"],
    ),
    ("broadcast_fee", "Quantas pessoas moram com você, contando com você?", None, ["household_members"]),
    ("broadcast_fee", "Como você prefere pagar: débito automático ou transferência?", None, ["payment_method"]),
    ("broadcast_fee", "Em nome de quem está a conta?", None, ["account_holder"]),
    ("broadcast_fee", "Quem é o titular da conta?", None, ["account_holder"]),
    ("broadcast_fee", "Which day in March 1977 exactly?", ["birth_date"], ["birth_date"]),
    (
        "broadcast_fee",
        "Thanks, postcode updated to 70029. What is your payment method?",
        ["payment_method"],
        ["payment_method"],
    ),
    (
        "broadcast_fee",
        "I need it because the broadcasting fee is charged per flat. Could you tell me your street and house number, postcode and city?",
        None,
        ["street", "house_number", "postcode", "city"],
    ),
    ("child_benefit", "What is your child's first name?", None, ["child_given_names"]),
    ("child_benefit", "What is your child's name?", None, ["child_given_names"]),
    ("child_benefit", "When was your child born?", None, ["child_birth_date"]),
    ("child_benefit", "When was Lucas born?", ["child_birth_date"], ["child_birth_date"]),
    ("child_benefit", "How are you related to the child?", None, ["child_relationship"]),
    (
        "child_benefit",
        "Is this your biological child, an adopted child, a foster child or a stepchild?",
        None,
        ["child_relationship"],
    ),
    ("child_benefit", "Does the child live with you?", None, ["child_lives_in_household"]),
    ("child_benefit", "Does your child live in your household?", None, ["child_lives_in_household"]),
    ("child_benefit", "How many other children live in your household?", None, ["other_children"]),
    ("child_benefit", "Do you have any other children living with you? If so, how many?", None, ["other_children"]),
    ("child_benefit", "What is your tax identification number?", None, ["tax_id"]),
    ("child_benefit", "What is your marital status?", None, ["marital_status"]),
    ("child_benefit", "Are you married, single, divorced or widowed?", None, ["marital_status"]),
    (
        "child_benefit",
        "Which bank account should the child benefit be paid into? Please give me the IBAN.",
        None,
        ["iban"],
    ),
    ("child_benefit", "Since when has the child been in your care?", None, ["foster_since"]),
    ("child_benefit", "Wie heißt Ihr Kind mit Vornamen?", None, ["child_given_names"]),
    ("child_benefit", "Wann ist Ihr Kind geboren?", None, ["child_birth_date"]),
    ("child_benefit", "In welchem Verhältnis stehen Sie zum Kind?", None, ["child_relationship"]),
    ("child_benefit", "Lebt das Kind bei Ihnen im Haushalt?", None, ["child_lives_in_household"]),
    ("child_benefit", "Wie viele weitere Kinder leben bei Ihnen?", None, ["other_children"]),
    ("child_benefit", "Como se chama a criança?", None, ["child_given_names"]),
    ("child_benefit", "Qual é o nome do seu filho?", None, ["child_given_names"]),
    ("child_benefit", "Quando seu filho nasceu?", None, ["child_birth_date"]),
    ("child_benefit", "A criança mora com você?", None, ["child_lives_in_household"]),
    ("child_benefit", "Quantos outros filhos moram com você?", None, ["other_children"]),
    ("child_benefit", "Qual é a sua relação com a criança?", None, ["child_relationship"]),
    ("child_benefit", "Thanks. And your own date of birth?", None, ["birth_date"]),
    ("child_benefit", "Thank you, Ana. What is your surname?", None, ["family_name"]),
    ("address_registration", "Wann sind Sie in die neue Wohnung eingezogen?", None, ["move_in_date"]),
    ("address_registration", "Você tem mais de uma nacionalidade, ou só a brasileira?", None, ["nationalities"]),
    (
        "address_registration",
        "Em que cidade você morava antes?",
        ["previous_country", "previous_city"],
        ["previous_city"],
    ),
    (
        "address_registration",
        "Since you're moving from abroad, which city did you live in?",
        ["previous_city"],
        ["previous_city"],
    ),
    (
        "address_registration",
        "Da Sie aus dem Ausland zugezogen sind, in welchem Staat haben Sie zuletzt gewohnt?",
        ["previous_country", "previous_city"],
        ["previous_country"],
    ),
    (
        "address_registration",
        "Como você veio do exterior, de qual país você está se mudando?",
        ["previous_country", "previous_city"],
        ["previous_country"],
    ),
    ("tax_id_request", "When did you register at the Bürgeramt?", None, ["registration_date"]),
    ("tax_id_request", "Como você prefere receber a carta: por correio ou por e-mail?", None, ["delivery"]),
    ("tax_id_request", "Wie lautete Ihr Geburtsname?", None, ["birth_name"]),
    (
        "tax_id_request",
        "Is your birth name different from your family name Okafor?",
        ["birth_name_differs", "birth_date"],
        ["birth_name_differs"],
    ),
    ("bank_account", "What's your monthly net income, roughly?", None, ["monthly_net_income"]),
    ("bank_account", "Wie viel verdienen Sie netto im Monat?", None, ["monthly_net_income"]),
    ("bank_account", "Você é obrigado a pagar impostos nos EUA?", None, ["us_tax_liable"]),
    ("bank_account", "Do you already have a German tax ID?", None, ["has_tax_id"]),
    ("bank_account", "Zur Postleitzahl 10115 gehört welche Stadt?", ["city", "phone"], ["city"]),
    ("health_insurance", "Who is your employer?", None, ["employer_name"]),
    ("health_insurance", "Você já teve plano de saúde na Alemanha antes?", None, ["previously_insured_in_germany"]),
    ("health_insurance", "Which insurance company were you with before?", None, ["previous_insurer"]),
    ("health_insurance", "Qual é a sua renda mensal aproximada?", None, ["monthly_income"]),
    ("health_insurance", "Já que você é estudante, em qual universidade você estuda?", ["university"], ["university"]),
    ("rental_application", "How many people will be moving in with you?", None, ["occupants"]),
    ("rental_application", "Haben Sie Haustiere?", None, ["has_pets"]),
    ("rental_application", "Quem é o seu senhorio atual?", None, ["current_landlord"]),
    ("daycare_registration", "Ab wann brauchen Sie den Kita-Platz?", None, ["care_start_date"]),
    ("daycare_registration", "What is your child's date of birth?", None, ["child_birth_date"]),
    ("daycare_registration", "Wann ist Ihr Kind geboren?", None, ["child_birth_date"]),
    ("daycare_registration", "Qual é o primeiro nome do seu filho?", None, ["child_given_names"]),
    ("daycare_registration", "Wie heißt das Geschwisterkind mit Vornamen?", None, ["sibling_given_names"]),
    ("daycare_registration", "Are you currently working?", None, ["parent_employed"]),
    ("child_benefit", "Quantas outras crianças vivem na sua casa?", None, ["other_children"]),
    ("child_benefit", "When was your daughter born?", ["child_birth_date"], ["child_birth_date"]),
    ("child_benefit", "Qual é a data de nascimento do seu filho?", None, ["child_birth_date"]),
    ("child_benefit", "Und wie lautet der Vorname Ihres Sohnes?", None, ["child_given_names"]),
    ("electricity_contract", "What is the meter number on your electricity meter?", None, ["meter_number"]),
    ("electricity_contract", "Wie hoch ist Ihr geschätzter Jahresverbrauch?", None, ["annual_consumption"]),
    (
        "electricity_contract",
        "Wie möchten Sie zahlen: per Lastschrift oder per Überweisung?",
        None,
        ["payment_method"],
    ),
    ("electricity_contract", "Como você prefere pagar a conta de luz?", None, ["payment_method"]),
    (
        "electricity_contract",
        "Wie viele Kilowattstunden verbrauchen Sie ungefähr im Jahr?",
        None,
        ["annual_consumption"],
    ),
    (
        "child_benefit",
        "Como se chama a criança, e quando ela nasceu?",
        None,
        ["child_given_names", "child_birth_date"],
    ),
    ("broadcast_fee", "Since when have you lived in the flat?", None, ["start_date"]),
    ("tax_id_request", "Is your family name Barbosa?", ["birth_date"], ["family_name"]),
    ("child_benefit", "Wie heißen Sie mit Vornamen?", None, ["given_names"]),
    (
        "broadcast_fee",
        "How many people live with you, and is it your main home?",
        None,
        ["secondary_residence", "household_members"],
    ),
    ("tax_id_request", "Please give me your street, as well as your postcode.", None, ["street", "postcode"]),
]


@pytest.mark.parametrize(("form_type", "text", "missing", "expected"), NATURAL_TURNS)
def test_natural_question(form_type, text, missing, expected):
    form = FORMS[form_type]
    assert detect_fields(form, text, missing) == [f["name"] for f in form["fields"] if f["name"] in expected]


# Natural questions of the pre-freeze review's second round, 20 or more per language and form group; `known` fields
# are left out of `missing`.
ROUND2_TURNS = json.loads((Path(__file__).resolve().parent / "data/natural_questions.json").read_text("utf-8"))


@pytest.mark.parametrize("row", ROUND2_TURNS, ids=lambda row: f"{row['lang']}-{row['form_type']}-{row['text'][:40]}")
def test_round2_natural_question(row):
    form = FORMS[row["form_type"]]
    missing = [f["name"] for f in form["fields"] if f["name"] not in row["known"]]
    expected = [f["name"] for f in form["fields"] if f["name"] in row["expected"]]
    assert detect_fields(form, row["text"], missing) == expected


@pytest.mark.parametrize(
    ("form_type", "text", "expected"),
    [
        # A time clause after a conjunction, or opening the sentence, asks its date.
        ("address_registration", "Qual é a sua nova rua e quando você se mudou?", ["street", "move_in_date"]),
        ("electricity_contract", "When you moved in, what was the date?", ["move_in_date"]),
        (
            "electricity_contract",
            "Wie war der Zählerstand, und wann war der Einzug?",
            ["move_in_date", "meter_reading"],
        ),
        # Only a sentence that opens with a possession cue asks the yes/no field of a shared phrase.
        ("bank_account", "Wie lautet Ihre deutsche Steuer-ID?", ["has_tax_id", "tax_id"]),
        ("bank_account", "Und haben Sie eine Steuer-ID?", ["has_tax_id"]),
        # "in Deutschland" beside a previous-residence word asks no previous city.
        (
            "address_registration",
            "Ziehen Sie aus dem Ausland zu, oder hatten Sie zuletzt eine Wohnung in Deutschland?",
            ["moved_from_abroad"],
        ),
        # A header line above still anchors the question.
        ("address_registration", "**Geburtsort:**\nIn welcher Stadt?", ["birth_city"]),
    ],
)
def test_round2_mechanisms_stay_narrow(form_type, text, expected):
    assert detect_fields(FORMS[form_type], text) == expected
