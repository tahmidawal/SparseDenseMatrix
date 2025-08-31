#!/bin/bash
#SBATCH --job-name=swae_u_chi_5x5x5_latent4_TEST_FIXED
#SBATCH --output=logs/swae_u_chi_5x5x5_latent4_inference_%j.out
#SBATCH --error=logs/swae_u_chi_5x5x5_latent4_inference_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=gpuA40x4
#SBATCH --account=bcqs-delta-gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Create logs directory if it doesn't exist
mkdir -p logs

# Load conda module if available
module load anaconda3_cpu 2>/dev/null || \
module load miniconda3 2>/dev/null || \
module load conda 2>/dev/null || \
echo "No conda module found, using system conda..."

# Initialize conda for bash
eval "$(conda shell.bash hook)" 2>/dev/null || true

# Activate the LIIF environment
echo "Activating conda environment: liif_env"
conda activate liif_env

EPOCHS=${EPOCHS:-50}
BATCH_SIZE=${BATCH_SIZE:-64}
TRAIN_SIZE=${TRAIN_SIZE:-8000}
VAL_SIZE=${VAL_SIZE:-1000}
TEST_SIZE=${TEST_SIZE:-1000}
N_POINTS=${N_POINTS:-1000}
MODEL=${MODEL:-dilated}
KERNEL_SIZE=${KERNEL_SIZE:-257}
WIDTH=${WIDTH:-64}
BLOCKS=${BLOCKS:-8}
LAMBDA_PDE=${LAMBDA_PDE:-1e-2}
SOURCE_TYPES=${SOURCE_TYPES:-sine,cosine}

echo "==== TRAINING ===="
python3 train.py \
  --epochs ${EPOCHS} \
  --batch_size ${BATCH_SIZE} \
  --train_size ${TRAIN_SIZE} \
  --val_size ${VAL_SIZE} \
  --test_size ${TEST_SIZE} \
  --n_points ${N_POINTS} \
  --model ${MODEL} \
  --kernel_size ${KERNEL_SIZE} \
  --width ${WIDTH} \
  --blocks ${BLOCKS} \
  --lambda_pde ${LAMBDA_PDE} \
  --source_types ${SOURCE_TYPES} \
  --save_dir /u/tawal/0825-ML-Decomposition/outputs

STATUS=$?
echo "Training exit code: ${STATUS}"

echo "==== EVALUATION ===="
python3 eval.py \
  --checkpoint /u/tawal/0825-ML-Decomposition/outputs/checkpoints/best_model.pt \
  --test_size ${TEST_SIZE} \
  --n_points ${N_POINTS} \
  --batch_size ${BATCH_SIZE} \
  --source_types ${SOURCE_TYPES} \
  --save_dir /u/tawal/0825-ML-Decomposition/outputs

echo "Done."


