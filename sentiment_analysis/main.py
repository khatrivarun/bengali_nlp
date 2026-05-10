import spacy
from spacy.tokens import DocBin
from datasets import load_dataset

# Initialize blank Bengali model
nlp = spacy.blank("bn")


def convert_sentiment_to_docbin(dataset):
    db = DocBin()

    for item in dataset:
        # Bengali sentence for sentiment analysis exists in the INDIC REVIEW slice
        text = item.get("INDIC REVIEW", item.get("text", item.get("sentence", "")))

        # Label for sentiment of the sentence
        label = item.get("LABEL", item.get("label", ""))

        # Skip empty rows
        if not text:
            continue

        # Dataset Entry creation
        doc = nlp.make_doc(str(text))

        # Map the label to spaCy's categorical format
        is_positive = str(label).strip().lower() == "positive"
        doc.cats = {
            "POSITIVE": 1.0 if is_positive else 0.0,
            "NEGATIVE": 0.0 if is_positive else 1.0,
        }

        # Add the entry to the dataset
        db.add(doc)

    return db


try:
    print("Downloading IndicSentiment Bengali Dataset...")
    train_dataset = load_dataset(
        "ai4bharat/IndicSentiment",
        "translation-bn",
        split="test",
        trust_remote_code=True,
    )
    validation_dataset = load_dataset(
        "ai4bharat/IndicSentiment",
        "translation-bn",
        split="validation",
        trust_remote_code=True,
    )

    convert_sentiment_to_docbin(train_dataset).to_disk(
        "../spacy_datasets/sentiment_analysis/train.spacy"
    )
    convert_sentiment_to_docbin(validation_dataset).to_disk(
        "../spacy_datasets/sentiment_analysis/validation.spacy"
    )

except Exception as e:
    print(f"Error: {e}")
