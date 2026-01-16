"""
Example implementation of the 4 perturbation pipelines using HuggingFace.
This shows how to use the prompts from prompts.py with the model pattern from model.py
"""

from transformers import pipeline
import torch
from prompts import (
    BACK_TRANSLATION_TO_FRENCH_SYSTEM,
    BACK_TRANSLATION_TO_FRENCH_USER,
    BACK_TRANSLATION_TO_ENGLISH_SYSTEM,
    BACK_TRANSLATION_TO_ENGLISH_USER,
    PARAPHRASING_SYSTEM,
    PARAPHRASING_USER,
    BULLET_POINTS_SYSTEM,
    BULLET_POINTS_USER,
    LENGTHENING_SYSTEM,
    LENGTHENING_USER,
    create_messages
)


class PerturbationPipelines:
    """
    A class to manage all 4 perturbation pipelines using HuggingFace.
    """
    
    def __init__(self, model_id="openai/gpt-oss-20b", max_new_tokens=256):
        """
        Initialize the HuggingFace pipeline.
        
        Args:
            model_id: The HuggingFace model identifier
            max_new_tokens: Maximum number of tokens to generate
        """
        self.max_new_tokens = max_new_tokens
        
        print(f"Loading model: {model_id}")
        self.pipe = pipeline(
            "text-generation",
            model=model_id,
            torch_dtype="auto",
            device_map="auto",
        )
        print("Model loaded successfully!")
    
    def _generate(self, messages):
        """
        Internal method to generate text from messages.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
        
        Returns:
            Generated text string
        """
        outputs = self.pipe(
            messages,
            max_new_tokens=self.max_new_tokens,
        )
        return outputs[0]["generated_text"][-1]["content"]
    
    # ========================================================================
    # PIPELINE 1: BACK TRANSLATION
    # ========================================================================
    
    def back_translate(self, text):
        """
        Apply back translation perturbation (English -> French -> English).
        
        Args:
            text: Original English text
        
        Returns:
            Back-translated English text
        """
        print(f"\n[Back Translation] Original: {text[:100]}...")
        
        # Step 1: English to French
        messages_to_french = create_messages(
            BACK_TRANSLATION_TO_FRENCH_SYSTEM,
            BACK_TRANSLATION_TO_FRENCH_USER,
            text
        )
        french_text = self._generate(messages_to_french)
        print(f"[Back Translation] French: {french_text[:100]}...")
        
        # Step 2: French back to English
        messages_to_english = create_messages(
            BACK_TRANSLATION_TO_ENGLISH_SYSTEM,
            BACK_TRANSLATION_TO_ENGLISH_USER,
            french_text
        )
        back_translated = self._generate(messages_to_english)
        print(f"[Back Translation] Result: {back_translated[:100]}...")
        
        return back_translated
    
    # ========================================================================
    # PIPELINE 2: PARAPHRASING
    # ========================================================================
    
    def paraphrase(self, text):
        """
        Apply paraphrasing perturbation.
        
        Args:
            text: Original text
        
        Returns:
            Paraphrased text
        """
        print(f"\n[Paraphrase] Original: {text[:100]}...")
        
        messages = create_messages(
            PARAPHRASING_SYSTEM,
            PARAPHRASING_USER,
            text
        )
        paraphrased = self._generate(messages)
        print(f"[Paraphrase] Result: {paraphrased[:100]}...")
        
        return paraphrased
    
    # ========================================================================
    # PIPELINE 3: BULLET POINTS
    # ========================================================================
    
    def to_bullet_points(self, text):
        """
        Convert text to bullet points perturbation.
        
        Args:
            text: Original text
        
        Returns:
            Bullet point formatted text
        """
        print(f"\n[Bullet Points] Original: {text[:100]}...")
        
        messages = create_messages(
            BULLET_POINTS_SYSTEM,
            BULLET_POINTS_USER,
            text
        )
        bullet_points = self._generate(messages)
        print(f"[Bullet Points] Result: {bullet_points[:100]}...")
        
        return bullet_points
    
    # ========================================================================
    # PIPELINE 4: LENGTHENING
    # ========================================================================
    
    def lengthen(self, text):
        """
        Apply lengthening perturbation.
        
        Args:
            text: Original short text
        
        Returns:
            Lengthened text
        """
        print(f"\n[Lengthen] Original: {text[:100]}...")
        
        messages = create_messages(
            LENGTHENING_SYSTEM,
            LENGTHENING_USER,
            text
        )
        lengthened = self._generate(messages)
        print(f"[Lengthen] Result: {lengthened[:100]}...")
        
        return lengthened
    
    # ========================================================================
    # BATCH PROCESSING
    # ========================================================================
    
    def apply_all_perturbations(self, text):
        """
        Apply all 4 perturbations to a text.
        
        Args:
            text: Original text
        
        Returns:
            Dictionary with all perturbation results
        """
        return {
            "original": text,
            "back_translated": self.back_translate(text),
            "paraphrased": self.paraphrase(text),
            "bullet_points": self.to_bullet_points(text),
            "lengthened": self.lengthen(text)
        }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Sample text for demonstration
    sample_text = """Machine learning models have shown remarkable progress in natural 
    language processing tasks. These models can understand context, generate coherent 
    text, and perform complex reasoning."""
    
    print("=" * 80)
    print("INITIALIZING PERTURBATION PIPELINES")
    print("=" * 80)
    
    # Initialize pipelines (you can change the model_id)
    pipelines = PerturbationPipelines(
        model_id="openai/gpt-oss-20b",  # Change to your preferred model
        max_new_tokens=256
    )
    
    print("\n" + "=" * 80)
    print("TESTING INDIVIDUAL PIPELINES")
    print("=" * 80)
    
    # Test each pipeline individually
    print("\n### Pipeline 1: Back Translation ###")
    back_translated = pipelines.back_translate(sample_text)
    
    print("\n### Pipeline 2: Paraphrasing ###")
    paraphrased = pipelines.paraphrase(sample_text)
    
    print("\n### Pipeline 3: Bullet Points ###")
    bullet_points = pipelines.to_bullet_points(sample_text)
    
    print("\n### Pipeline 4: Lengthening ###")
    short_text = "The model works well."
    lengthened = pipelines.lengthen(short_text)
    
    print("\n" + "=" * 80)
    print("TESTING ALL PERTURBATIONS AT ONCE")
    print("=" * 80)
    
    # Apply all perturbations
    results = pipelines.apply_all_perturbations(sample_text)
    
    print("\n### ALL RESULTS ###")
    for key, value in results.items():
        print(f"\n{key.upper()}:")
        print(value)
        print("-" * 40)
