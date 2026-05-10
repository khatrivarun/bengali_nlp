import spacy
from spacy.tokens import Doc, DocBin
from datasets import load_dataset
from spacy.training import iob_to_biluo, biluo_tags_to_spans

# Initialize blank Bengali model for vocab
nlp = spacy.blank("bn")


# Method to convert the NER dataset into a spaCy dataset
def convert_ner_to_docbin(split_name, limit=None):
    # Download and load the dataset from HuggingFace directly
    dataset = load_dataset(
        "ai4bharat/naamapadam", "bn", split=split_name, trust_remote_code=True
    )

    # Limit the dataset whenever specified
    if limit:
        dataset = dataset.select(range(limit))

    print(dataset.features)
    label_list = dataset.features["ner_tags"].feature.names

    # Final Dataset to be stored
    spacy_dataset = DocBin()

    # Looping across the dataset
    for item in dataset:
        words = item["tokens"]

        # Map integer IDs back to IOB tags (B-PER, I-ORG, etc.)
        ner_tags = [label_list[tag] for tag in item["ner_tags"]]

        # Create the Doc object manually using words
        doc = Doc(nlp.vocab, words=words)

        try:
            # Step 1: Convert IOB tags to BILUO tags
            biluo_tags = iob_to_biluo(ner_tags)

            # Step 2: Convert BILUO tags to actual entity spans
            doc.ents = biluo_tags_to_spans(doc, biluo_tags)

            # Add the doc into the spacy dataset
            spacy_dataset.add(doc)
        except ValueError:
            # Skip sentences with alignment issues
            continue

    return spacy_dataset


# Generate binary files for spaCy train command
convert_ner_to_docbin("train", limit=10000).to_disk(
    "../spacy_datasets/named_entity_recognition/train.spacy"
)
convert_ner_to_docbin("validation").to_disk(
    "../spacy_datasets/named_entity_recognition/validation.spacy"
)
print("Successfully generated SpaCy datasets for Named Entity Recognition")
