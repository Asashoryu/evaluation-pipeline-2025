#!/usr/bin/env python3
"""
Extract evaluation results for all gen 23 models across all checkpoints.
This script compiles entity tracking and wugs results for plotting.
"""

import os
import re
import json
import pandas as pd
from pathlib import Path

# Define models and checkpoints
MODELS = ['t', 'ti', 'tim']
CHECKPOINTS = {
    '142-1Mwords': 1,
    '280-2Mwords': 2,
    '420-3Mwords': 3,
    '560-4Mwords': 4,
    '700-5Mwords': 5,
    '840-6Mwords': 6,
    '980-7Mwords': 7,
    '1120-8Mwords': 8,
    '1258-9Mwords': 9,
    '1398-10Mwords': 10,
    '2796-20Mwords': 20,
    '4240-30Mwords': 30,
    '5692-40Mwords': 40,
    '7144-50Mwords': 50,
    '8596-60Mwords': 60,
    '10048-70Mwords': 70,
    '11494-80Mwords': 80,
    '12938-90Mwords': 90,
    '14378-100Mwords': 100,
}

TASKS = {
    'entity_tracking': 'Entity Tracking',
    'wug_adj': 'WUG Adjectives',
    'wug_past': 'WUG Past Tense'
}

def extract_score_from_log(log_file):
    """Extract accuracy or Spearman's Rho from SLURM log file."""
    try:
        with open(log_file, 'r') as f:
            content = f.read()
            # Look for ### AVERAGE ACCURACY (entity tracking)
            match = re.search(r'### AVERAGE ACCURACY\s*\n\s*([0-9.]+)', content)
            if match:
                return float(match.group(1))
            # Look for ### AVERAGE SPEARMAN'S RHO (wug tasks) - can be negative
            match = re.search(r"### AVERAGE SPEARMAN'S RHO\s*\n\s*([-0-9.]+)", content)
            if match:
                return float(match.group(1)) * 100  # Convert to percentage
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
    return None

def find_log_file(job_id, task_id):
    """Find the log file for a specific task."""
    log_file = f"/data1/ososovskyy/babylm_eval/slurm_logs/eval_gen23_{job_id}_{task_id}.out"
    if os.path.exists(log_file):
        return log_file
    return None

def calculate_task_id(model_idx, checkpoint_idx, task_idx):
    """Calculate SLURM array task ID."""
    num_checkpoints = len(CHECKPOINTS)
    num_tasks = len(TASKS)
    return model_idx * (num_checkpoints * num_tasks) + checkpoint_idx * num_tasks + task_idx

def main():
    job_id = 5864
    
    results = []
    
    checkpoint_list = list(CHECKPOINTS.keys())
    task_list = list(TASKS.keys())
    
    print("Extracting results from SLURM logs...")
    print(f"Total evaluations expected: {len(MODELS)} models × {len(CHECKPOINTS)} checkpoints × {len(TASKS)} tasks = {len(MODELS) * len(CHECKPOINTS) * len(TASKS)}")
    print()
    
    completed = 0
    missing = 0
    
    for model_idx, model in enumerate(MODELS):
        for checkpoint_idx, checkpoint in enumerate(checkpoint_list):
            mwords = CHECKPOINTS[checkpoint]
            
            for task_idx, task in enumerate(task_list):
                task_id = calculate_task_id(model_idx, checkpoint_idx, task_idx)
                log_file = find_log_file(job_id, task_id)
                
                if log_file:
                    score = extract_score_from_log(log_file)
                    if score is not None:
                        results.append({
                            'model': model,
                            'checkpoint': checkpoint,
                            'mwords': mwords,
                            'task': task,
                            'task_name': TASKS[task],
                            'score': score,
                            'task_id': task_id
                        })
                        completed += 1
                    else:
                        print(f"⚠️  No score found in log for {model} {checkpoint} {task} (task {task_id})")
                        missing += 1
                else:
                    print(f"❌ Missing log file for {model} {checkpoint} {task} (task {task_id})")
                    missing += 1
    
    print()
    print(f"✅ Successfully extracted: {completed}/{len(MODELS) * len(CHECKPOINTS) * len(TASKS)}")
    print(f"❌ Missing or incomplete: {missing}/{len(MODELS) * len(CHECKPOINTS) * len(TASKS)}")
    print()
    
    if not results:
        print("No results found! Jobs may still be running.")
        return
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV
    output_csv = "/data1/ososovskyy/LLaVA-ST-BabyLM-Configuration/gen23_all_eval_results.csv"
    df.to_csv(output_csv, index=False)
    print(f"📊 Results saved to: {output_csv}")
    
    # Create pivot tables for each task
    for task in task_list:
        task_df = df[df['task'] == task].pivot(index='model', columns='mwords', values='score')
        task_csv = f"/data1/ososovskyy/LLaVA-ST-BabyLM-Configuration/gen23_{task}_results.csv"
        task_df.to_csv(task_csv)
        print(f"   - {TASKS[task]}: {task_csv}")
    
    # Print summary statistics
    print()
    print("=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    for task in task_list:
        task_data = df[df['task'] == task]
        print(f"\n{TASKS[task]}:")
        print("-" * 80)
        
        for model in MODELS:
            model_data = task_data[task_data['model'] == model]
            if len(model_data) > 0:
                print(f"  {model.upper():5s}: {model_data['score'].mean():.2f}% (avg) | "
                      f"Range: {model_data['score'].min():.2f}% - {model_data['score'].max():.2f}%")
    
    print()
    print("=" * 80)
    
    # Save detailed JSON for plotting
    results_json = {
        'models': MODELS,
        'checkpoints': {k: v for k, v in CHECKPOINTS.items()},
        'tasks': TASKS,
        'data': results
    }
    
    json_output = "/data1/ososovskyy/LLaVA-ST-BabyLM-Configuration/gen23_all_eval_results.json"
    with open(json_output, 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"📊 JSON results saved to: {json_output}")

if __name__ == "__main__":
    main()
