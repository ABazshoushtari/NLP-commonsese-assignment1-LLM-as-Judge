#!/usr/bin/env python3
"""
Debug script to test the Judge class with actual API calls.
This helps identify exactly where the JSON parsing is failing.
"""

import sys
import os
import json

# Add judgment directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'judgment'))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("Note: python-dotenv not installed, using system environment variables")

from judgment import Judge, JudgeResult, extract_json

def test_json_extraction():
    """Test the JSON extraction function with various formats."""
    print("="*70)
    print("TEST 1: JSON Extraction Function")
    print("="*70)
    
    test_cases = [
        ('Clean JSON', '{"factual_consistency_1to5": 4, "clarity_1to5": 5, "keypoints_coverage_1to5": 4, "overall_1to10": 8, "hallucination_flags": [], "missing_key_points": [], "explanation": "Good summary"}'),
        ('With markdown fences', '```json\n{"factual_consistency_1to5": 4}\n```'),
        ('With extra text before', 'Here is the evaluation:\n{"factual_consistency_1to5": 4}'),
        ('With newlines', '{\n  "factual_consistency_1to5": 4,\n  "clarity_1to5": 5\n}'),
        ('Wrapped in quotes', '"\n  {"factual_consistency_1to5": 4}"'),  # More realistic error case
        ('Extra junk before JSON', 'Some text\n\n{"factual_consistency_1to5": 4}'),
    ]
    
    for name, test_input in test_cases:
        print(f"\n{name}:")
        print(f"  Input: {repr(test_input[:50])}...")
        try:
            result = extract_json(test_input)
            print(f"  Output: {repr(result[:50])}...")
            # Try to parse
            data = json.loads(result)
            print(f"  ✅ Parseable JSON with {len(data)} fields")
        except Exception as e:
            print(f"  ❌ Error: {e}")


def test_judge_with_small_example():
    """Test Judge with a tiny document."""
    print("\n" + "="*70)
    print("TEST 2: Judge with Small Example (gemma3_4b)")
    print("="*70)
    
    # Check API key
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("❌ OPENROUTER_API_KEY not found in environment")
        print("   Set it with: export OPENROUTER_API_KEY='your-key'")
        return
    
    print(f"✅ API Key found: {api_key[:10]}...")
    
    # Create judge (use actual gemma3_4b model from your config)
    config = {
        'provider': 'openrouter',
        'name': 'Gemma4B',
        'model': 'google/gemma-3-4b-it:free',  # Gemma 3 4B free
        'temperature': 0.0,
        'max_output_tokens': 512
    }
    
    print(f"\nInitializing judge: {config['model']}")
    judge = Judge(config)
    
    # Test documents
    doc = "The quick brown fox jumps over the lazy dog. This is a simple test sentence about an animal."
    summary = "A fox jumps over a dog."
    
    print(f"\nDocument: {doc}")
    print(f"Summary: {summary}")
    print("\nCalling LLM judge...")
    
    try:
        result = judge.judge(doc, summary)
        print("\n✅ SUCCESS!")
        print(f"  Overall score: {result.overall_1to10}")
        print(f"  Factual consistency: {result.factual_consistency_1to5}")
        print(f"  Clarity: {result.clarity_1to5}")
        print(f"  Key points coverage: {result.keypoints_coverage_1to5}")
        print(f"  Explanation: {result.explanation[:100]}...")
        
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        print("\nDebug info:")
        
        # Try to get the raw response
        try:
            prompt = f"""SOURCE DOCUMENT:
---
{doc}
---

CANDIDATE SUMMARY:
---
{summary}
---

Evaluate the summary and return ONLY a JSON object (no other text) with these fields:
factual_consistency_1to5 (integer 1-5)
clarity_1to5 (integer 1-5)
keypoints_coverage_1to5 (integer 1-5)
overall_1to10 (integer 1-10)
hallucination_flags (list of strings, empty array if none)
missing_key_points (list of strings, empty array if none)
explanation (string, 3-6 sentences)
"""
            print(f"  Prompt sent (first 200 chars): {prompt[:200]}...")
        except Exception as debug_e:
            print(f"  Could not show prompt: {debug_e}")


def test_different_judges():
    """Test with different judge models."""
    print("\n" + "="*70)
    print("TEST 3: Different Judge Models")
    print("="*70)
    
    judges_config = [
        ('OpenAI GPT-4o-mini', {
            'provider': 'openai',
            'name': 'GPT4oMini',
            'model': 'gpt-4o-mini',
            'temperature': 0.0,
            'max_output_tokens': 512
        }, 'OPENAI_API_KEY'),
        ('OpenRouter Gemma 3 4B (free)', {
            'provider': 'openrouter',
            'name': 'Gemma4B',
            'model': 'google/gemma-3-4b-it:free',  # Gemma 3 4B free
            'temperature': 0.0,
            'max_output_tokens': 512
        }, 'OPENROUTER_API_KEY'),
    ]
    
    doc = "The cat sat on the mat. It was a sunny day."
    summary = "A cat on a mat during sunshine."
    
    for name, config, key_name in judges_config:
        print(f"\n{name}:")
        
        # Check API key
        if not os.getenv(key_name):
            print(f"  ⏭️  Skipped: {key_name} not set")
            continue
        
        try:
            judge = Judge(config)
            result = judge.judge(doc, summary)
            print(f"  ✅ Success! Score: {result.overall_1to10}/10")
        except Exception as e:
            print(f"  ❌ Failed: {str(e)[:100]}")


def main():
    print("\n╔════════════════════════════════════════════════════════════════════╗")
    print("║              JUDGE DEBUG SCRIPT                                    ║")
    print("╚════════════════════════════════════════════════════════════════════╝\n")
    
    # Run tests
    test_json_extraction()
    test_judge_with_small_example()
    test_different_judges()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("\nIf tests pass:")
    print("  ✅ The judgment code is working correctly")
    print("  ➡️  Re-run: ./fix_and_rerun.sh")
    print("\nIf tests fail:")
    print("  ❌ Check the error messages above")
    print("  ➡️  The issue may be with API keys or model responses")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
