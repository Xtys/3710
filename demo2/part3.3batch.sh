#!/bin/bash
#SBATCH --job-name=part3_3_dawnbench      # Job name
#SBATCH --partition=a100                  # Use the A100 GPU partition
#SBATCH --gres=gpu:1                      # Request 1 full GPU
#SBATCH --cpus-per-task=4                 # Number of CPU cores
#SBATCH --mem=32G                         # Memory allocation
#SBATCH --time=01:00:00                   # Time limit (hh:mm:ss)
#SBATCH --output=logs/part3_3_%j.out      # Standard output (logs/%j = job ID)
#SBATCH --error=logs/part3_3_%j.err       # Standard error log

# Load modules (adjust depending on UQ Rangpur setup)
module load anaconda
module load cuda/11.8
module load cudnn/8.7.0

# Activate your Python environment
source activate pytorch

echo "Running on host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES = $CUDA_VISIBLE_DEVICES"

# Run the notebook with papermill (executes all cells and saves results)
papermill Part3.3.ipynb Part3.3_output.ipynb
