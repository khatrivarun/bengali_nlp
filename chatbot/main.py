import spacy
from openai import OpenAI

# ---------------------------------------------------------
# 1. LOAD THE ANALYZERS (Your Custom spaCy Models)
# ---------------------------------------------------------
print("Loading Bengali NER Module...")
nlp_ner = spacy.load("../models/named_entity_recognition/model-best")

print("Loading Bengali POS Module...")
nlp_pos = spacy.load("../models/parts_of_speech/model-best")

print("Loading Bengali Sentiment Module...")
nlp_sentiment = spacy.load("../models/sentiment_analysis/model-best")

# ---------------------------------------------------------
# 2. CONNECT TO THE SPEAKER (LM Studio + Gemma 4)
# ---------------------------------------------------------
print("Connecting to Gemma 4 via LM Studio...")
# Ensure your LM Studio Local Server is running on port 1234!
client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

print("\n" + "=" * 60)
print("SYSTEM ONLINE: Custom Bengali NLP + Gemma 4")
print("Type 'exit' or 'quit' to shut down.")
print("=" * 60)

# ---------------------------------------------------------
# 3. THE CONVERSATION LOOP
# ---------------------------------------------------------
while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Shutting down... Goodbye!")
        break

    # --- STEP A: Analyze Entities (Who, What, Where) ---
    doc_ner = nlp_ner(user_input)
    locations = [ent.text for ent in doc_ner.ents if ent.label_ == "LOC"]
    persons = [ent.text for ent in doc_ner.ents if ent.label_ == "PER"]
    organizations = [ent.text for ent in doc_ner.ents if ent.label_ == "ORG"]

    # --- STEP B: Analyze Grammar (Actions and Objects) ---
    doc_pos = nlp_pos(user_input)
    actions = [token.text for token in doc_pos if token.tag_ == "VM"]  # Main Verbs
    topics = [
        token.text for token in doc_pos if token.tag_ in ["NP", "NC"]
    ]  # Nouns/Noun Phrases

    # --- STEP C: Analyze Sentiment (Emotion) ---
    doc_sentiment = nlp_sentiment(user_input)
    detected_emotion = max(doc_sentiment.cats, key=doc_sentiment.cats.get)
    emotion_confidence = doc_sentiment.cats[detected_emotion]

    # --- STEP D: Build the "Hidden Prompt" ---
    # This prevents hallucinations and forces the LLM to understand the Bengali structure.
    system_prompt = "You are a highly intelligent, empathetic, and helpful Bengali AI assistant. Always reply in fluent, natural Bengali."

    context_hints = []

    # Inject NER hints
    if persons:
        context_hints.append(
            f"The user mentioned these people: {', '.join(persons)}. Acknowledge them."
        )
    if locations:
        context_hints.append(
            f"The user is talking about these locations: {', '.join(locations)}."
        )
    if organizations:
        context_hints.append(
            f"The user referenced these organizations: {', '.join(organizations)}."
        )

    # Inject POS hints
    if actions:
        context_hints.append(
            f"The core actions/verbs the user is discussing are: {', '.join(actions)}."
        )
    if topics:
        context_hints.append(f"The core subjects/objects are: {', '.join(topics)}.")

    # Inject Sentiment hints (only if the model is confident)
    if emotion_confidence > 0.70:
        if detected_emotion == "NEGATIVE":
            context_hints.append(
                "CRITICAL: The user is expressing a NEGATIVE or frustrated sentiment. Be highly empathetic, apologetic, or soothing in your response."
            )
        elif detected_emotion == "POSITIVE":
            context_hints.append(
                "The user is expressing a POSITIVE or happy sentiment. Match their energy and be enthusiastic."
            )

    if context_hints:
        system_prompt += " " + " ".join(context_hints)

    # --- STEP E: Generate the Response ---
    try:
        # LM Studio intercepts any model name, so "local-model" works perfectly
        combined_prompt = f"{system_prompt}\n\nHere is what the user said: {user_input}"
        response = client.chat.completions.create(
            model="local-model",
            messages=[
                {"role": "user", "content": combined_prompt},
            ],
            temperature=0.6,  # Good balance of focus and conversational flow
            # Thinking model requires a bunch of tokens
            max_tokens=65536,
        )

        bot_reply = response.choices[0].message.content

        # Print debugging output so you can screenshot it for your assignment report!
        print("\n" + "-" * 40)
        print("🔍 [NLP Pipeline Output - System Prompt Injected]")
        if persons or locations or organizations:
            print(f"   Entities : {', '.join(persons + locations + organizations)}")
        if actions or topics:
            print(
                f"   Grammar  : Actions({', '.join(actions)}), Topics({', '.join(topics)})"
            )
        print(f"   Emotion  : {detected_emotion} ({emotion_confidence:.2%})")
        print("-" * 40)

        print(f"\n Bengali Expert: {bot_reply}")

    except Exception as e:
        print(f"\nError connecting to LM Studio: {e}")
