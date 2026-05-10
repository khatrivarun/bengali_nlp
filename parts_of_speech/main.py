import requests
import spacy
from spacy.tokens import Doc, DocBin
import random

# Initialize blank Bengali model
nlp = spacy.blank("bn")


def create_docbin(data_split):
    # Create new spacy dataset
    spacy_dataset = DocBin()
    for item in data_split:
        # New dataset entry
        doc = Doc(nlp.vocab, words=item["words"])

        # Assign the POS tags to each token's tag_ attribute
        try:
            for i, tag in enumerate(item["tags"]):
                doc[i].tag_ = tag
            spacy_dataset.add(doc)
        except ValueError:
            # Catch any rare misalignment errors in the raw text
            continue

    return spacy_dataset


# Method to download the dataset
# and transforming it into
def prepare_pos_data():
    url = "https://raw.githubusercontent.com/banglanlp/bnlp-resources/main/pos/train_data_IITKGP.tsv"
    print("Downloading the BanglaNLP Parts of Speech Dataset")

    # Downloading the TSV file
    response = requests.get(url)
    lines = response.text.strip().split("\n")

    # Converting the TSV file
    # into sentences, words and tags
    sentences = []
    current_words = []
    current_tags = []

    # The Dataset basically is
    # parts of sentences in each line
    # with its tag next to the part
    # seperated by a tab space
    #
    # Each new sentence is seperated by
    # a new line
    print("Parsing TSV data...")
    for line in lines:
        line = line.strip()

        # If we have encountered an empty line
        # Form the sentence with the words and tags
        # and reset currently viewed words and tags
        if not line:
            if current_words:
                sentences.append({"words": current_words, "tags": current_tags})
                current_words = []
                current_tags = []
            continue

        # Split the word and tag
        parts = line.split("\t")
        if len(parts) >= 2:
            current_words.append(parts[0])
            current_tags.append(parts[1])

    # Catch the last sentence if there's no trailing newline
    if current_words:
        sentences.append({"words": current_words, "tags": current_tags})

    print(f"Total sentences extracted: {len(sentences)}")

    # Shuffle and split the data (80% Train, 20% Validation)
    random.seed(42)
    random.shuffle(sentences)

    # Split the dataset into training and
    # validation dataset
    split_idx = int(len(sentences) * 0.8)
    train_data = sentences[:split_idx]
    validation_data = sentences[split_idx:]

    # Convert the dataset into spacy dataset
    print("Generating .spacy files...")
    create_docbin(train_data).to_disk("../spacy_datasets/parts_of_speech/train.spacy")
    create_docbin(validation_data).to_disk(
        "../spacy_datasets/parts_of_speech/validation.spacy"
    )


if __name__ == "__main__":
    prepare_pos_data()
