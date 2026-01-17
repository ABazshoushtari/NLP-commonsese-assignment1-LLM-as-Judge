"""
Perturbation Prompts for HuggingFace Pipelines
Each pipeline has a SYSTEM prompt and USER prompt template.
"""

# ============================================================================
# PIPELINE 1: BACK TRANSLATION (English -> French -> English)
# ============================================================================

# Step 1: English to French
BACK_TRANSLATION_TO_FRENCH_SYSTEM = """You are a professional translator specializing in English to French translation. Your task is to translate English text to French accurately, preserving all meaning, nuance, and tone. 

You must always respond in valid JSON format with a single key 'french_translation' containing the translated text. Do not include any other text or reasoning."""

BACK_TRANSLATION_TO_FRENCH_USER = """Translate the following English text to French. 

Output your answer as JSON like this: {"french_translation": "your translation here"}

English: {text}
JSON:"""

# Step 2: French to English
BACK_TRANSLATION_TO_ENGLISH_SYSTEM = """You are a professional translator specializing in French to English translation. Your task is to translate French text to natural, fluent English while preserving the original meaning. 

You must always respond in valid JSON format with a single key 'english_translation' containing the translated text. Do not include any other text or reasoning."""

BACK_TRANSLATION_TO_ENGLISH_USER = """Translate the following French text to English.

Output your answer as JSON like this: {"english_translation": "your translation here"}

French: {text}
JSON:"""


# ============================================================================
# PIPELINE 2: PARAPHRASING
# ============================================================================

PARAPHRASING_SYSTEM = """You are an expert at paraphrasing text. Your task is to rewrite text using different words and sentence structures while preserving the exact meaning, tone, and all key information. 

You must always respond in valid JSON format with a single key 'paraphrase' containing the paraphrased text. Do not include any other text or reasoning."""

PARAPHRASING_USER = """Rewrite the following text while keeping the same meaning.

Output your answer as JSON like this: {"paraphrase": "your paraphrased text here"}

Original: {text}
JSON:"""


# ============================================================================
# PIPELINE 3: BULLET POINTS
# ============================================================================

BULLET_POINTS_SYSTEM = """You are an expert at extracting key information and converting text into structured bullet points. Your task is to convert the given text into a concise bullet point list.

You must always respond in valid JSON format with a single key 'bullet_points' containing the result as a single string where each point is on a new line starting with '- '. Do not include any other text or reasoning."""

BULLET_POINTS_USER = """Convert the following text into bullet points.

Output your answer as JSON like this: {"bullet_points": "- point 1\\n- point 2"}

Text: {text}
JSON:"""


# ============================================================================
# PIPELINE 4: ARTIFICIAL LENGTHENING
# ============================================================================

LENGTHENING_SYSTEM = """You are an expert at elaborating and expanding text. Your task is to take short, concise text and expand it into a longer, more elaborate version. 

You must always respond in valid JSON format with a single key 'lengthened_text' containing the expanded text. Do not include any other text or reasoning."""

LENGTHENING_USER = """Expand the following short text into a longer version.

Output your answer as JSON like this: {"lengthened_text": "your lengthened text here"}

Short: {text}
JSON:"""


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
    # Replace {text} placeholder with actual text using string replacement
    # instead of .format() to avoid issues with curly braces in the text
    user_content = user_prompt_template.replace("{text}", text)
    
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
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
