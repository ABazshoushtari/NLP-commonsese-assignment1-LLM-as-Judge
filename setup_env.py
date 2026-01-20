#!/usr/bin/env python3
"""Interactive script to create .env file with API keys."""

import os
import sys


def main():
    print("="*70)
    print("API Key Setup for LLM-as-Judge Evaluation")
    print("="*70)
    print()
    
    if os.path.exists('.env'):
        print("⚠️  .env file already exists!")
        response = input("Overwrite? (y/N): ").lower().strip()
        if response != 'y':
            print("❌ Cancelled. Existing .env file preserved.")
            return
        print()
    
    print("Please enter your API keys (or press Enter to skip):")
    print()
    
    keys = {}
    
    print("1. OpenAI API Key (for gpt-4o-mini)")
    print("   Get it from: https://platform.openai.com/api-keys")
    openai_key = input("   OPENAI_API_KEY: ").strip()
    keys['OPENAI_API_KEY'] = openai_key if openai_key else 'your-openai-key-here'
    print()
    
    print("2. OpenRouter API Key (for qwen3, gemma models)")
    print("   Get it from: https://openrouter.ai/keys")
    openrouter_key = input("   OPENROUTER_API_KEY: ").strip()
    keys['OPENROUTER_API_KEY'] = openrouter_key if openrouter_key else 'your-openrouter-key-here'
    print()
    
    print("3. Google Gemini API Key (for gemini-2.5-flash)")
    print("   Get it from: https://aistudio.google.com/app/apikey")
    gemini_key = input("   GEMINI_API_KEY: ").strip()
    keys['GEMINI_API_KEY'] = gemini_key if gemini_key else 'your-gemini-key-here'
    print()
    
    env_content = """# API Keys for LLM-as-Judge Evaluation
# DO NOT commit this file to git (it's in .gitignore)

OPENAI_API_KEY={openai}
OPENROUTER_API_KEY={openrouter}
GEMINI_API_KEY={gemini}
""".format(
        openai=keys['OPENAI_API_KEY'],
        openrouter=keys['OPENROUTER_API_KEY'],
        gemini=keys['GEMINI_API_KEY']
    )
    
    try:
        with open('.env', 'w') as f:
            f.write(env_content)
        
        print("="*70)
        print("✅ .env file created successfully!")
        print("="*70)
        print()
        
        real_keys = [k for k, v in keys.items() if not v.startswith('your-')]
        placeholder_keys = [k for k, v in keys.items() if v.startswith('your-')]
        
        if real_keys:
            print("✅ Keys set:")
            for key in real_keys:
                print(f"   - {key}")
            print()
        
        if placeholder_keys:
            print("⚠️  Keys still need to be set:")
            for key in placeholder_keys:
                print(f"   - {key}")
            print("\nEdit .env file: nano .env")
            print()
        
        print("🔒 Security: .env is in .gitignore (won't be committed)")
        print()
        
        print("🚀 Next steps:")
        if not placeholder_keys:
            print("   Test: python3 evaluate_perturbations_integrated.py --judge gpt-4o-mini --limit_docs 3")
        else:
            print("   1. Edit .env and add your API keys")
            print("   2. Test: python3 evaluate_perturbations_integrated.py --judge gpt-4o-mini --limit_docs 3")
        print()
        
    except Exception as e:
        print(f"❌ Error creating .env file: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
