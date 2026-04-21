#!/bin/bash

#SBATCH --job-name=mt_train
#SBATCH --output=logs/mt_train-job.out
#SBATCH --error=logs/mt_train-job.err

#SBATCH --account=ling22800
#SBATCH --partition=caslake

#SBATCH --time=01:00:00

#SBATCH --nodes=1
#SBATCH --mem-per-cpu=8GB

# For script debuggin and testing
echo "For debugging and testing purposes:"
echo "Running on $(hostname)"
echo "$(date)"
echo "$(date +%s)"

echo "Activating conda environment"
source activate /project/ling22800/envs/lstm

# Define argument variables
DATA_DIR="/project/ling22800/common/mt/data"
MODEL_NAME="checkpoints"
SRC_LANG="de"
TGT_LANG="en"
EPOCHS=20
BATCH_SIZE=128
LR=0.001
HIDDEN_DIM=512
EMBED_DIM=256
NUM_LAYERS=2
DROPOUT=0.3
CLIP=1.0
TEACHER_FORCING=1.0
TEACHER_FORCING_END=0.5
MIN_FREQ=2

# Run training
echo "Running training"
python train.py \
    --data_dir "$DATA_DIR" \
    --model_name "$MODEL_NAME" \
    --src_lang $SRC_LANG \
    --tgt_lang $TGT_LANG \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --hidden_dim $HIDDEN_DIM \
    --embed_dim $EMBED_DIM \
    --num_layers $NUM_LAYERS \
    --dropout $DROPOUT \
    --clip $CLIP \
    --teacher_forcing $TEACHER_FORCING \
    --teacher_forcing_end $TEACHER_FORCING_END \
    --min_freq $MIN_FREQ
