#!/bin/bash
#SBATCH --job-name=download_vqa
#SBATCH --output=logs/download_vqa_%j.out
#SBATCH --error=logs/download_vqa_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --partition=normal

# ======================================================
# 📥 VQA DATASET DOWNLOAD JOB
# ======================================================
# Downloads VQAv2 validation images (~33GB) to HuggingFace cache
# Runs overnight to ensure complete download without interruption

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate llava-st

echo "============================================"
echo "📥 DOWNLOADING VQA DATASET"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start: $(date)"
echo "Target: HuggingFaceM4/VQAv2 (validation split)"
echo "Expected size: ~33GB"
echo "============================================"
echo ""

# Set HuggingFace cache to ensure persistence
export HF_HOME=/home1/ososovskyy/.cache/huggingface
export HF_DATASETS_CACHE=/home1/ososovskyy/.cache/huggingface/datasets

# Export PYTHONPATH
export PYTHONPATH=/data1/ososovskyy/babylm_eval:${PYTHONPATH:-}

# Create Python script to download and cache the dataset
cat > /tmp/download_vqa_${SLURM_JOB_ID}.py <<'EOF'
import sys
from datasets import load_dataset
import aiohttp

print("Starting VQA dataset download...")
print("This will download ~33GB of validation images")
print("Download location: ~/.cache/huggingface/datasets/")
print("")

try:
    # Load dataset with extended timeout for large image downloads
    dataset = load_dataset(
        "HuggingFaceM4/VQAv2",
        split="validation",
        storage_options={
            'client_kwargs': {
                'timeout': aiohttp.ClientTimeout(total=7200)  # 2 hour timeout per file
            }
        }
    )

    print(f"\n✅ Download complete!")
    print(f"Dataset size: {len(dataset)} examples")
    print(f"Dataset features: {dataset.features}")
    print(f"Cache location: {dataset.cache_files}")

    # Verify a sample to ensure images are accessible
    print("\n🔍 Verifying sample image...")
    sample = dataset[0]
    if 'image' in sample:
        print(f"✅ Sample image accessible: {sample['image']}")

    sys.exit(0)

except Exception as e:
    print(f"\n❌ Download failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
EOF

# Run the download script
python /tmp/download_vqa_${SLURM_JOB_ID}.py

EXIT_CODE=$?

# Cleanup temp script
rm -f /tmp/download_vqa_${SLURM_JOB_ID}.py

echo ""
echo "============================================"
echo "End: $(date)"
echo "Exit code: $EXIT_CODE"
echo "============================================"

# Show cache size
if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "📊 Cache Statistics:"
    du -sh ~/.cache/huggingface/datasets/ 2>/dev/null || echo "Cache directory not found"
fi

exit $EXIT_CODE
