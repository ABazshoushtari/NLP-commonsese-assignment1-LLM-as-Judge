"""
API Rate Configuration
Adjust these based on your API tier and observed rate limits

Based on testing:
- gpt-4o-mini and qwen3 work fine with faster rates
- gemma models need slower rates on OpenRouter free tier
- gemini needs conservative rates for free tier
"""

# Provider-level defaults (seconds between API calls)
PROVIDER_DELAYS = {
    'openai': 1.0,      # gpt-4o-mini: Fast, high limits (60 req/min)
    'openrouter': 2.0,   # qwen3: Works well at 30 req/min
    'gemini': 4.5,      # Conservative for free tier (13 req/min)
    'default': 3.0      # Fallback
}

# Model-specific overrides (for models that need slower rates)
MODEL_SPECIFIC_DELAYS = {
    # Gemma models on OpenRouter free tier need slower rates
    'gemma3_27b': 7.0,   # 8.5 req/min - free tier sensitive
    'gemma3_12b': 7.0,   # 8.5 req/min - free tier sensitive
    'gemma3_4b': 7.0,    # 8.5 req/min - free tier sensitive
}

# Judge configuration with all settings
JUDGE_API_CONFIG = {
    'gpt-4o-mini': {
        'provider': 'openai',
        'delay': 1.0,           # Fast - tested and works well (60 req/min)
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,  # Wait time if rate limit hit
        'description': 'OpenAI GPT-4o mini - High rate limit, fast'
    },
    'qwen3': {
        'provider': 'openrouter',
        'delay': 2.0,           # Good balance - tested and works well (30 req/min)
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Qwen2.5-Coder-32B on OpenRouter - Moderate rate'
    },
    'gemini-2.5-flash': {
        'provider': 'gemini',
        'delay': 4.5,           # Conservative for free tier (13 req/min)
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Google Gemini 2.5 Flash - Free tier, conservative'
    },
    'gemma3_27b': {
        'provider': 'openrouter',
        'delay': 7.0,           # Slow - free tier very sensitive (8.5 req/min)
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Gemma 3 27B on OpenRouter free - Slow rate needed'
    },
    'gemma3_12b': {
        'provider': 'openrouter',
        'delay': 7.0,           # Slow - free tier very sensitive (8.5 req/min)
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Gemma 3 12B on OpenRouter free - Slow rate needed'
    },
    'gemma3_4b': {
        'provider': 'openrouter',
        'delay': 7.0,           # Slow - free tier very sensitive (8.5 req/min)
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Gemma 3 4B on OpenRouter free - Slow rate needed'
    },
}

def get_delay_for_judge(judge_name):
    """
    Get the configured delay for a specific judge
    
    Args:
        judge_name: Name of the judge (e.g., 'gpt-4o-mini', 'qwen3')
    
    Returns:
        float: Delay in seconds between API calls
    """
    if judge_name in JUDGE_API_CONFIG:
        return JUDGE_API_CONFIG[judge_name]['delay']
    
    # Fallback to model-specific
    if judge_name in MODEL_SPECIFIC_DELAYS:
        return MODEL_SPECIFIC_DELAYS[judge_name]
    
    # Fallback to default
    return PROVIDER_DELAYS.get('default', 3.0)

def get_full_config(judge_name):
    """
    Get full configuration for a judge
    
    Args:
        judge_name: Name of the judge
    
    Returns:
        dict: Full configuration including delay, retries, timeout, etc.
    """
    return JUDGE_API_CONFIG.get(judge_name, {
        'provider': 'default',
        'delay': 3.0,
        'max_retries': 3,
        'timeout': 30,
        'rate_limit_wait': 60,
        'description': 'Default configuration'
    })

def get_provider_delay(provider_name):
    """
    Get default delay for a provider
    
    Args:
        provider_name: Provider name (e.g., 'openai', 'openrouter')
    
    Returns:
        float: Default delay for the provider
    """
    return PROVIDER_DELAYS.get(provider_name, PROVIDER_DELAYS['default'])

def print_config_summary():
    """Print a summary of all configured judges"""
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
    # Test the configuration
    print_config_summary()
    
    # Test getting delays
    print("\n\nTest get_delay_for_judge():")
    for judge in ['gpt-4o-mini', 'qwen3', 'gemma3_27b', 'unknown_judge']:
        delay = get_delay_for_judge(judge)
        print(f"  {judge}: {delay}s")
