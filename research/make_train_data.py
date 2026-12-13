"""Generate synthetic training sentences from templates.

The templates were written separately from the hand-written test set in
`data/test.tsv`. Exact duplicates of test sentences are removed.
"""

import csv
import random
from pathlib import Path

DATA = Path(__file__).parent / "data"
PER_LABEL_PER_LANGUAGE = 300

# Symptom phrases that fit after "I have" in each language.
SYMPTOMS = {
    "en": {
        "emergency": [
            "chest pain",
            "tightness in my chest",
            "pain spreading from my chest to my jaw",
            "trouble breathing",
            "shortness of breath",
            "a drooping face",
            "slurred speech",
            "sudden weakness on one side",
            "a numb arm and a crooked smile",
            "heavy bleeding",
            "bleeding that will not stop",
            "a seizure",
            "fits",
            "swelling in my throat",
            "taken too many pills",
            "swallowed poison",
            "thoughts of killing myself",
            "fainted twice",
            "severe stomach pain",
            "unbearable pain in my belly",
        ],
        "urgent": [
            "a fever",
            "a high temperature",
            "vomiting",
            "nausea",
            "a headache",
            "a migraine",
            "dizziness",
            "diarrhea",
            "burning when I urinate",
            "an earache",
            "a sprained wrist",
            "a swollen ankle",
            "back pain",
            "a toothache",
            "a red painful eye",
            "stomach cramps",
            "body aches",
            "extreme tiredness",
            "a painful swollen knee",
            "constipation",
        ],
        "minor": [
            "a cough",
            "a sore throat",
            "a runny nose",
            "a blocked nose",
            "sneezing",
            "a rash",
            "itchy skin",
            "a scratchy throat",
            "a stuffy nose",
            "some itching",
        ],
    },
    "hi": {
        "emergency": [
            "seene mein dard",
            "chhati mein jakdan",
            "seene se jabde tak dard",
            "saans lene mein takleef",
            "saans phoolna",
            "chehra ek taraf jhukna",
            "bolne mein ladkhadahat",
            "ek taraf achanak kamzori",
            "haath sunn aur munh tedha",
            "bahut zyada khoon behna",
            "khoon band na hona",
            "mirgi ka daura",
            "jhatke",
            "gale mein soojan",
            "bahut saari goliyan kha lena",
            "zeher pee lena",
            "khudkushi ke khayal",
            "do baar behoshi",
            "pet mein bahut tez dard",
            "pet mein asahniya dard",
        ],
        "urgent": [
            "bukhar",
            "tez taap",
            "ulti",
            "matli",
            "sir dard",
            "aadhe sir ka dard",
            "chakkar",
            "dast",
            "peshab mein jalan",
            "kaan dard",
            "kalai mein moch",
            "takhne mein soojan",
            "kamar dard",
            "daant dard",
            "aankh laal aur dard",
            "pet mein marod",
            "badan dard",
            "bahut thakan",
            "ghutne mein soojan aur dard",
            "kabz",
        ],
        "minor": [
            "khansi",
            "gale mein kharash",
            "naak behna",
            "band naak",
            "cheenk",
            "chakatte",
            "khujli",
            "gala kharab",
            "zukaam se band naak",
            "halki kharish",
        ],
    },
    "fr": {
        "emergency": [
            "une douleur à la poitrine",
            "un serrement dans la poitrine",
            "une douleur de la poitrine jusqu'à la mâchoire",
            "du mal à respirer",
            "un essoufflement",
            "le visage qui tombe",
            "des difficultés à parler",
            "une faiblesse soudaine d'un côté",
            "le bras engourdi et la bouche tordue",
            "une hémorragie",
            "un saignement qui ne s'arrête pas",
            "une crise d'épilepsie",
            "des convulsions",
            "la gorge qui enfle",
            "pris trop de comprimés",
            "avalé du poison",
            "des idées suicidaires",
            "perdu connaissance deux fois",
            "un violent mal de ventre",
            "une douleur insupportable au ventre",
        ],
        "urgent": [
            "de la fièvre",
            "une forte température",
            "des vomissements",
            "des nausées",
            "mal à la tête",
            "une migraine",
            "des vertiges",
            "la diarrhée",
            "des brûlures en urinant",
            "mal à l'oreille",
            "le poignet foulé",
            "la cheville enflée",
            "mal au dos",
            "une rage de dents",
            "un œil rouge et douloureux",
            "des crampes d'estomac",
            "des courbatures",
            "une fatigue extrême",
            "le genou gonflé et douloureux",
            "une constipation",
        ],
        "minor": [
            "une toux",
            "mal à la gorge",
            "le nez qui coule",
            "le nez bouché",
            "des éternuements",
            "une éruption cutanée",
            "des démangeaisons",
            "la gorge irritée",
            "le nez pris",
            "des rougeurs qui grattent",
        ],
    },
}

FRAMES = {
    "en": [
        "I have {s}.",
        "I've got {s} since this morning.",
        "Since yesterday I have had {s}.",
        "Doctor, I have {s}.",
        "My mother has {s}.",
        "There is {s} and it started an hour ago.",
        "Please help, I have {s}.",
        "{s}",
    ],
    "hi": [
        "Mujhe {s} hai.",
        "Subah se {s} ho raha hai.",
        "Kal se mujhe {s} hai.",
        "Doctor sahab, {s} ki shikayat hai.",
        "Meri mummy ko {s} hai.",
        "Ek ghante se {s} shuru hua hai.",
        "Jaldi dekhiye, {s} hai.",
        "{s}",
    ],
    "fr": [
        "J'ai {s}.",
        "J'ai {s} depuis ce matin.",
        "Depuis hier, j'ai {s}.",
        "Docteur, j'ai {s}.",
        "Ma mère a {s}.",
        "Il y a une heure, j'ai commencé à avoir {s}.",
        "Aidez-moi, j'ai {s}.",
        "{s}",
    ],
}

# {n} is a symptom the patient denies or no longer has; {s} is what they have now.
DISTRACTOR_FRAMES = {
    "en": [
        "I don't have {n}, but I have {s}.",
        "No sign of {n}, only {s}.",
        "I had {n} last month, now I have {s}.",
        "I have {s}, not {n}.",
    ],
    "hi": [
        "{n} nahi hai, lekin {s} hai.",
        "{n} bilkul nahi, sirf {s}.",
        "Pichhle mahine {n} tha, ab {s} hai.",
        "{s} hai, {n} nahi.",
    ],
    "fr": [
        "Je n'ai pas {n}, mais j'ai {s}.",
        "Aucun signe de {n}, seulement {s}.",
        "J'ai eu {n} le mois dernier, maintenant j'ai {s}.",
        "J'ai {s}, pas {n}.",
    ],
}

NO_SYMPTOM_FRAMES = {
    "en": [
        "I don't have {n}.",
        "No {n} at all.",
        "I had {n} before but it is completely gone.",
        "The {n} stopped and I feel fine now.",
    ],
    "hi": [
        "Mujhe {n} nahi hai.",
        "{n} bilkul nahi hai.",
        "Pehle {n} tha par ab poori tarah theek hai.",
        "{n} band ho gaya, ab main theek hoon.",
    ],
    "fr": [
        "Je n'ai pas {n}.",
        "Pas du tout {n}.",
        "J'avais {n} avant mais c'est complètement fini.",
        "Plus rien : {n}, c'est passé et je vais bien.",
    ],
}

NOT_MEDICAL = {
    "en": [
        "Hi there.",
        "Is this thing working?",
        "Mic check.",
        "I want an appointment.",
        "I need my prescription renewed.",
        "Where is the billing counter?",
        "Thank you, goodbye.",
        "I am here for a routine check.",
        "Can I get a copy of my records?",
        "Do you take insurance?",
    ],
    "hi": [
        "Namaste.",
        "Kya yeh chal raha hai?",
        "Mic check kar raha hoon.",
        "Mujhe appointment leni hai.",
        "Meri dawai ka parcha dobara bana dijiye.",
        "Bill counter kahan hai?",
        "Dhanyavaad, chalta hoon.",
        "Main routine jaanch ke liye aaya hoon.",
        "Kya mujhe apne records mil sakte hain?",
        "Aap insurance lete hain?",
    ],
    "fr": [
        "Salut.",
        "Est-ce que ça marche ?",
        "Je teste le micro.",
        "Je veux un rendez-vous.",
        "Il me faut un renouvellement d'ordonnance.",
        "Où est le guichet de facturation ?",
        "Merci, au revoir.",
        "Je viens pour un contrôle de routine.",
        "Puis-je avoir une copie de mon dossier ?",
        "Acceptez-vous l'assurance ?",
    ],
}


def sentence(lang: str, label: str, rng: random.Random) -> str:
    symptoms = SYMPTOMS[lang]
    every_symptom = [s for group in symptoms.values() for s in group]

    if label == "none":
        if rng.random() < 0.3:
            return rng.choice(NOT_MEDICAL[lang])
        text = rng.choice(NO_SYMPTOM_FRAMES[lang]).format(n=rng.choice(every_symptom))
    elif rng.random() < 0.35:
        current = rng.choice(symptoms[label])
        other = rng.choice([s for s in every_symptom if s != current])
        text = rng.choice(DISTRACTOR_FRAMES[lang]).format(s=current, n=other)
    else:
        text = rng.choice(FRAMES[lang]).format(s=rng.choice(symptoms[label]))
    return text[0].upper() + text[1:]


def main() -> None:
    rng = random.Random(0)
    with open(DATA / "test.tsv", encoding="utf-8") as file:
        test_texts = {
            row["text"].lower() for row in csv.DictReader(file, delimiter="\t")
        }

    rows = []
    for lang in SYMPTOMS:
        for label in ("emergency", "urgent", "minor", "none"):
            seen: set[str] = set()
            for _ in range(PER_LABEL_PER_LANGUAGE * 20):
                text = sentence(lang, label, rng)
                if text.lower() not in test_texts:
                    seen.add(text)
                if len(seen) == PER_LABEL_PER_LANGUAGE:
                    break
            rows += [(lang, label, text) for text in sorted(seen)]

    rng.shuffle(rows)
    with open(DATA / "train.tsv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(("lang", "label", "text"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} training sentences")


if __name__ == "__main__":
    main()
