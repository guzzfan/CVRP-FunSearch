# Automated Heuristic Design for CVRP via Large Language Models

## Overview

This repository contains the final project code for CS5491\. We use a FunSearch\-style evolutionary loop with Large Language Models \(DeepSeek\) to automatically discover priority heuristics for the Capacitated Vehicle Routing Problem \(CVRP\)\. The framework features subprocess sandboxing, multi\-objective evaluation \(distance, simplicity, runtime\), and an island model\.

## Environment Setup

Python 3\.9\+ required\.

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure LLM API Key

Set your LLM API key \(required only for LLM search\)\. **Do not hardcode your key in the code**\.

#### Windows PowerShell

```powershell
$env:DEEPSEEK_API_KEY="your_api_key_here"
```

#### Linux / macOS

```bash
export DEEPSEEK_API_KEY="your_api_key_here"
```

## Reproducing Report Results

To reproduce the final results \(Table 1\) in the report on the A\-n32\-k5 instance, run the following command:

```bash
python scripts/run_final_experiments.py --instance data/A-n32-k5.vrp --calls 50
```

### Script Functions

- Runs the Nearest\-Neighbor and Clarke\-Wright Savings baselines\.

- Runs the evolutionary LLM search for 50 iterations\.

- Outputs the distance, AST node count, and runtime for comparison\.

- Saves the best discovered heuristic to `results/best_heuristic.py`\.

## Repository Structure

- `src/parser.py`: CVRPLIB instance loader\.

- `src/solver.py`: Constructive solver shell and feasibility checker\.

- `src/sandbox.py`: Isolated subprocess execution and AST validation\.

- `src/evaluator.py`: Multi\-objective evaluation \(Distance, AST complexity, Runtime\)\.

- `src/evolution.py`: Island\-model evolutionary search with AST deduplication\.

- `scripts/run_final_experiments.py`: One\-click script to reproduce all report results\.

