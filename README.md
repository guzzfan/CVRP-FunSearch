# Automated Heuristic Design for CVRP via Large Language Models

## Overview
This repository contains the final project code for CS5491. We use a FunSearch-style evolutionary loop with Large Language Models (DeepSeek) to automatically discover priority heuristics for the Capacitated Vehicle Routing Problem (CVRP).

## Environment Setup
1. Python 3.9+ required.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
3. Set your LLM API key (required only for LLM search):
   # Windows PowerShell
    $env:DEEPSEEK_API_KEY="your_api_key_here"
    # Linux/Mac
    export DEEPSEEK_API_KEY="your_api_key_here"