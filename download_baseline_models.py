#!/usr/bin/env python3
"""
Download BabyLM multimodal baseline models (GIT and Flamingo)
"""
import os
from huggingface_hub import snapshot_download

# Create directory for baselines
baseline_dir = "/data1/ososovskyy/babylm_baselines"
os.makedirs(baseline_dir, exist_ok=True)

print("="*70)
print("DOWNLOADING BABYLM MULTIMODAL BASELINE MODELS")
print("="*70)
print()

# Download GIT baseline
print("📥 Downloading GIT baseline...")
print("   Repository: BabyLM-community/babylm-multimodal-baseline-git")
try:
    git_path = snapshot_download(
        repo_id="BabyLM-community/babylm-multimodal-baseline-git",
        cache_dir=baseline_dir,
        local_dir=os.path.join(baseline_dir, "git"),
        local_dir_use_symlinks=False
    )
    print(f"   ✅ Downloaded to: {git_path}")
except Exception as e:
    print(f"   ❌ Error: {e}")

print()

# Download Flamingo baseline
print("📥 Downloading Flamingo baseline...")
print("   Repository: BabyLM-community/babylm-multimodal-baseline-flamingo")
try:
    flamingo_path = snapshot_download(
        repo_id="BabyLM-community/babylm-multimodal-baseline-flamingo",
        cache_dir=baseline_dir,
        local_dir=os.path.join(baseline_dir, "flamingo"),
        local_dir_use_symlinks=False
    )
    print(f"   ✅ Downloaded to: {flamingo_path}")
except Exception as e:
    print(f"   ❌ Error: {e}")

print()
print("="*70)
print("DOWNLOAD COMPLETE")
print("="*70)
print()
print("Models saved to:")
print(f"  GIT:      {baseline_dir}/git")
print(f"  Flamingo: {baseline_dir}/flamingo")
print()
print("To evaluate these baselines, run:")
print()
print("  # VQA Test (500 examples)")
print("  cd /data1/ososovskyy/babylm_eval")
print("  bash eval_multimodal.sh /data1/ososovskyy/babylm_baselines/git causal git dinov2")
print()
print("  # Winoground Test (100 examples)")  
print("  bash eval_multimodal.sh /data1/ososovskyy/babylm_baselines/flamingo causal flamingo dinov2")
print()
print("="*70)

