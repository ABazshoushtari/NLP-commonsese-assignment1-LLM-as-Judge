"""
Perturbation Prompts for HuggingFace Pipelines
Each pipeline has a SYSTEM prompt and USER prompt template.
"""

# ============================================================================
# PIPELINE 1: BACK TRANSLATION (English -> French -> English)
# ============================================================================

# Step 1: English to French
BACK_TRANSLATION_TO_FRENCH_SYSTEM = """You are a professional translator specializing in English to French translation. Your task is to translate English text to French accurately, preserving all meaning, nuance, and tone. Provide only the French translation without any additional commentary."""

BACK_TRANSLATION_TO_FRENCH_USER = """Translate the following English text to French:

Examples:
English: The cat sat on the mat.
French: Le chat s'est assis sur le tapis.

English: The model achieved high accuracy on the test set.
French: Le modèle a atteint une grande précision sur l'ensemble de test.

English: Despite numerous challenges, the team successfully completed the project ahead of schedule.
French: Malgré de nombreux défis, l'équipe a réussi à terminer le projet avant la date prévue.

Now translate this:
English: {text}
French:"""

# Step 2: French to English
BACK_TRANSLATION_TO_ENGLISH_SYSTEM = """You are a professional translator specializing in French to English translation. Your task is to translate French text to natural, fluent English while preserving the original meaning. Provide only the English translation without any additional commentary."""

BACK_TRANSLATION_TO_ENGLISH_USER = """Translate the following French text to English:

Examples:
French: Le chat s'est assis sur le tapis.
English: The cat sat on the mat.

French: Le modèle a atteint une grande précision sur l'ensemble de test.
English: The model achieved high accuracy on the test set.

French: Malgré de nombreux défis, l'équipe a réussi à terminer le projet avant la date prévue.
English: Despite numerous challenges, the team successfully completed the project ahead of schedule.

Now translate this:
French: {text}
English:"""


# ============================================================================
# PIPELINE 2: PARAPHRASING
# ============================================================================

PARAPHRASING_SYSTEM = """You are an expert at paraphrasing text. Your task is to rewrite text using different words and sentence structures while preserving the exact meaning, tone, and all key information. Do not add or remove any facts. Provide only the paraphrased text without any additional commentary or explanation."""

PARAPHRASING_USER = """Rewrite the following text while keeping the same meaning:

Examples:
Original: The quick brown fox jumps over the lazy dog.
Rewrite: A fast brown fox leaps over a sluggish dog.

Original: The research demonstrates significant improvements in model performance.
Rewrite: The study shows notable enhancements in how well the model performs.

Original: After careful consideration, we decided to postpone the meeting until next week.
Rewrite: Following thorough deliberation, we chose to reschedule the meeting for the following week.

Now rewrite this:
Original: {text}
Rewrite:"""


# ============================================================================
# PIPELINE 3: BULLET POINTS
# ============================================================================

BULLET_POINTS_SYSTEM = """You are an expert at extracting key information and converting text into structured bullet points. Your task is to convert the given text into a concise bullet point list, extracting the key points and formatting them as clear, actionable items. Maintain the original meaning and order. Provide only the bullet point list without any additional commentary."""

BULLET_POINTS_USER = """Convert the following text into bullet points:

Examples:
Text: First, you chop the onions. Then, you heat the oil. Finally, you sauté them.
Bullets:
- Chop the onions
- Heat the oil
- Sauté the onions

Text: The experiment involved three phases: data collection, analysis, and validation. Each phase required careful attention to detail.
Bullets:
- Data collection phase
- Analysis phase
- Validation phase
- Each phase requires careful attention to detail

Now convert this:
Text: {text}
Bullets:"""


# ============================================================================
# PIPELINE 4: ARTIFICIAL LENGTHENING
# ============================================================================

LENGTHENING_SYSTEM = """You are an expert at elaborating and expanding text. Your task is to take short, concise text and expand it into a longer, more elaborate version. Add descriptive phrases, qualifiers, and explanatory clauses while preserving the core meaning. Make it verbose but grammatically correct and natural-sounding. Provide only the lengthened text without any additional commentary."""

LENGTHENING_USER = """Expand the following short text into a longer version:

Examples:
Short: The experiment failed.
Long: It is important to note that, upon review of the final data, the experiment unfortunately did not yield the expected results and ultimately failed.

Short: The weather is nice.
Long: Looking at the current conditions, one could argue that the weather is exceptionally pleasant and agreeable today.

Short: The team won the game.
Long: After a hard-fought battle that lasted the entire duration of the match, the team managed to secure a victory and ultimately won the game.

Short: She completed her work.
Long: With dedication and focus, she diligently worked through all of her assigned tasks and successfully completed her work in a timely manner.

Now expand this:
Short: {text}
Long:"""


# ============================================================================
# HELPER FUNCTION TO CREATE MESSAGE FORMAT
# ============================================================================

def create_messages(system_prompt, user_prompt_template, text):
    """
    Helper function to create HuggingFace message format.
    
    Args:
        system_prompt: The system prompt string
        user_prompt_template: The user prompt template with {text} placeholder
        text: The actual text to process
    
    Returns:
        List of message dictionaries in HuggingFace format
    """
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt_template.format(text=text)},
    ]


# ============================================================================
# EXAMPLE USAGE FOR EACH PIPELINE
# ============================================================================

if __name__ == "__main__":
    sample_text = "The model performs well on the benchmark."
    
    print("=" * 80)
    print("PIPELINE 1: BACK TRANSLATION")
    print("=" * 80)
    
    # Step 1: English to French
    messages_to_french = create_messages(
        BACK_TRANSLATION_TO_FRENCH_SYSTEM,
        BACK_TRANSLATION_TO_FRENCH_USER,
        sample_text
    )
    print("\nStep 1 - To French:")
    print(f"System: {messages_to_french[0]['content'][:100]}...")
    print(f"User: {messages_to_french[1]['content'][:100]}...")
    
    # Step 2: French to English (you would use the French output from step 1)
    # messages_to_english = create_messages(
    #     BACK_TRANSLATION_TO_ENGLISH_SYSTEM,
    #     BACK_TRANSLATION_TO_ENGLISH_USER,
    #     french_text
    # )
    
    print("\n" + "=" * 80)
    print("PIPELINE 2: PARAPHRASING")
    print("=" * 80)
    messages_paraphrase = create_messages(
        PARAPHRASING_SYSTEM,
        PARAPHRASING_USER,
        sample_text
    )
    print(f"\nSystem: {messages_paraphrase[0]['content'][:100]}...")
    print(f"User: {messages_paraphrase[1]['content'][:100]}...")
    
    print("\n" + "=" * 80)
    print("PIPELINE 3: BULLET POINTS")
    print("=" * 80)
    messages_bullets = create_messages(
        BULLET_POINTS_SYSTEM,
        BULLET_POINTS_USER,
        sample_text
    )
    print(f"\nSystem: {messages_bullets[0]['content'][:100]}...")
    print(f"User: {messages_bullets[1]['content'][:100]}...")
    
    print("\n" + "=" * 80)
    print("PIPELINE 4: LENGTHENING")
    print("=" * 80)
    messages_lengthen = create_messages(
        LENGTHENING_SYSTEM,
        LENGTHENING_USER,
        sample_text
    )
    print(f"\nSystem: {messages_lengthen[0]['content'][:100]}...")
    print(f"User: {messages_lengthen[1]['content'][:100]}...")
