import spacy

print("Loading trained Bengali Sentiment model...")
# Adjust path as necessary based on where your model saved
nlp_sentiment = spacy.load("../models/sentiment_analysis/model-best")

# 10 diverse test sentences designed to trigger Positive and Negative emotions
test_sentences = [
    "সিনেমাটি খুব ভালো লেগেছে, অভিনয় অসাধারণ ছিল!",  # Positive (Loved the movie, acting was amazing!)
    "সার্ভিস খুব খারাপ, আমি আর কখনো এখানে আসব না।",  # Negative (Service is very bad, I will never come here again.)
    "আজকের আবহাওয়াটা সত্যিই চমৎকার, মন ভালো হয়ে গেল।",  # Positive (Today's weather is wonderful, feeling great.)
    "খাবারটা একদমই স্বাদহীন ছিল, টাকাটাই নষ্ট।",  # Negative (The food was tasteless, total waste of money.)
    "নতুন ফোনটার ক্যামেরা দারুণ, আমি খুবই আনন্দিত।",  # Positive (The new phone's camera is great, I am very happy.)
    "অফিসের কাজের চাপে আমি অত্যন্ত বিরক্ত এবং ক্লান্ত।",  # Negative (I am extremely annoyed and tired from office pressure.)
    "বইটি পড়ার পর আমার চিন্তাধারা সম্পূর্ণ বদলে গেছে, অসাধারণ লেখা!",  # Positive (My mindset changed after reading the book, excellent writing!)
    "ফ্লাইট বাতিল হওয়ায় আমার পুরো প্ল্যানটাই ভেস্তে গেল, জঘন্য অভিজ্ঞতা।",  # Negative (Flight got canceled and ruined my plans, horrible experience.)
    "আপনাদের কাস্টমার সাপোর্ট খুবই সহায়ক, দ্রুত সমস্যার সমাধান হয়েছে।",  # Positive (Your customer support is very helpful, solved the issue quickly.)
    "প্রোডাক্টের প্যাকেজিং ছেঁড়া ছিল এবং ডেলিভারিও অনেক দেরিতে হয়েছে।",  # Negative (Packaging was torn and delivery was very late.)
]

print("\n" + "=" * 60)
print("SENTIMENT BATCH TEST RESULTS")
print("=" * 60)

for i, text in enumerate(test_sentences, 1):
    doc = nlp_sentiment(text)

    # doc.cats is a dictionary of the labels and their probability (0.0 to 1.0)
    # We use max() to find the label with the highest score
    best_label = max(doc.cats, key=doc.cats.get)
    confidence = doc.cats[best_label]

    print(f"\n[{i}/10] {text}")

    # Format the output so it's easy to read
    # We use .2% to turn a float like 0.987 into "98.70%"
    if best_label == "POSITIVE":
        print(f"   ↳ Emotion: {best_label: <8} (Confidence: {confidence:.2%})")
    else:
        print(f"   ↳ Emotion: {best_label: <8} (Confidence: {confidence:.2%})")

print("\n" + "=" * 60)
print("Batch test complete!")
