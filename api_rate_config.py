"""API Rate Configuration - Adjust based on your API tier and rate limits"""

JUDGE_API_CONFIG = {
    'gpt-4o-mini': {
        'provider': 'openai',
        'delay': 1.0,
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'OpenAI GPT-4o mini (60 req/min)'
    },
    'qwen3': {
        'provider': 'openrouter',
        'delay': 2.0,
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Qwen 2.5 72B Instruct on OpenRouter (30 req/min)'
    },
    'gemini-2.5-flash': {
        'provider': 'gemini',
        'delay': 4.5,
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Google Gemini 2.5 Flash - Free tier (13 req/min)'
    },
    'gemma3_27b': {
        'provider': 'openrouter',
        'delay': 7.0,
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Gemma 3 27B on OpenRouter free (8.5 req/min)'
    },
    'gemma3_12b': {
        'provider': 'openrouter',
        'delay': 7.0,
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Gemma 3 12B on OpenRouter free (8.5 req/min)'
    },
    'gemma3_4b': {
        'provider': 'openrouter',
        'delay': 7.0,
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Gemma 3 4B on OpenRouter free (8.5 req/min)'
    },
}


def get_delay_for_judge(judge_name):
    """Get the configured delay for a specific judge."""
    if judge_name in JUDGE_API_CONFIG:
        return JUDGE_API_CONFIG[judge_name]['delay']
    return 3.0


def get_full_config(judge_name):
    """Get full configuration for a judge."""
    return JUDGE_API_CONFIG.get(judge_name, {
        'provider': 'default',
        'delay': 3.0,
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Default configuration'
    })


def print_config_summary():
    """Print a summary of all configured judges."""
    print("\n" + "="*70)
    print("API RATE CONFIGURATION SUMMARY")
    print("="*70)
    
    for judge_name, config in sorted(JUDGE_API_CONFIG.items()):
        delay = config['delay']
        req_per_min = 60 / delay
        print(f"\n{judge_name}:")
        print(f"  Provider: {config['provider']}")
        print(f"  Delay: {delay}s ({req_per_min:.1f} req/min)")
        print(f"  Description: {config['description']}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    print_config_summary()
    
    print("\n\nTest get_delay_for_judge():")
    for judge in ['gpt-4o-mini', 'qwen3', 'gemma3_27b', 'unknown_judge']:
        delay = get_delay_for_judge(judge)
        print(f"  {judge}: {delay}s")
