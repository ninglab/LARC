#!/bin/bash
#SBATCH -A PCON0041
#SBATCH --job-name=meea
#SBATCH --output=meea.out
#SBATCH --error=meea.err
#SBATCH --time=2-00:00:00
#SBATCH --mem=40G
#SBATCH --gpus 1

. ~/.bashrc
conda activate larc
which python3
python3 ./MEEA_PC_parallel.py
