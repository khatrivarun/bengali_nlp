import spacy

print("Loading trained Bengali NER model...")
nlp_ner = spacy.load("../models/named_entity_recognition/model-best")

test_sentences = [
    "সাকিব আল হাসান ঢাকায় এসেছেন।",
    "বাংলাদেশ ব্যাংক আজ নতুন নিয়ম জারি করেছে।",
    "প্রধানমন্ত্রী শেখ হাসিনা আগামীকাল দিল্লি যাবেন।",
    "অ্যাপল ক্যালিফোর্নিয়ায় তাদের নতুন আইফোন উন্মোচন করেছে।",
    "রবীন্দ্রনাথ ঠাকুর কলকাতায় জন্মগ্রহণ করেন।",
    "জাতিসংঘ বিশ্বশান্তি রক্ষায় কাজ করে।",
    "তামিম ইকবাল এবং মুশফিকুর রহিম মিরপুর স্টেডিয়ামে অনুশীলন করছেন।",
    "গুগল সুন্দর পিচাইকে তাদের সিইও হিসেবে নিয়োগ দিয়েছে।",
    "ঢাকা বিশ্ববিদ্যালয় বাংলাদেশের অন্যতম সেরা শিক্ষাপ্রতিষ্ঠান।",
    "লিওনেল মেসি আর্জেন্টিনার হয়ে বিশ্বকাপ জিতেছেন।",
]

print("\n" + "=" * 60)
print("NER BATCH TEST RESULTS")
print("=" * 60)

for i, text in enumerate(test_sentences, 1):
    doc = nlp_ner(text)

    print(f"\n[{i}/10] {text}")

    # Check if the model found any entities
    if doc.ents:
        for ent in doc.ents:
            # Print the extracted word and its predicted label
            print(f"   ↳ {ent.text} -> {ent.label_}")
    else:
        print("   ↳ [No entities detected]")

print("\n" + "=" * 60)
