import spacy

print("Loading trained Bengali POS model...")
# Adjust this path if you are running the script from a different directory
nlp_pos = spacy.load("../models/parts_of_speech/model-best")

# 10 diverse test sentences designed to trigger different grammatical structures
test_sentences = [
    "সাকিব আল হাসান ঢাকায় এসেছেন।",
    "আমি প্রতিদিন সকালে বই পড়ি।",
    "তারা মাঠে ফুটবল খেলছে।",
    "লাল গাড়িটি খুব দ্রুত চলছে।",
    "তুমি কি আজ স্কুলে যাবে?",
    "বৃষ্টির কারণে খেলা বন্ধ আছে।",
    "বাংলাদেশের প্রকৃতি অনেক সুন্দর।",
    "মা রান্নাঘরে খাবার তৈরি করছেন।",
    "ছেলেটি সততার সাথে কাজ করে।",
    "আমরা আগামী সপ্তাহে কক্সবাজার যাব।",
]

print("\n" + "=" * 60)
print("POS BATCH TEST RESULTS")
print("=" * 60)

for i, text in enumerate(test_sentences, 1):
    doc = nlp_pos(text)

    print(f"\n[{i}/10] {text}")

    # Iterate through every token (word) in the sentence
    for token in doc:
        # Print the word and its predicted POS tag
        print(f"   ↳ {token.text: <15} -> {token.tag_}")

print("\n" + "=" * 60)
