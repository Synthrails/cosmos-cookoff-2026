#!/bin/bash
#SBATCH --job-name=pi0_val
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:01
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=pi0_val_%j.out
#SBATCH --error=pi0_val_%j.err


# Run training
python run_validation_sweep.py