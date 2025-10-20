#!/bin/bash

  MODEL="meta-llama/Llama-3.1-8B"
  DATASET="human_eval"
  NUM_SAMPLES=164
  MAX_STEPS=512

  # Baseline
  echo "Running baseline (full model)..."
  torchrun benchmark.py \
      --model $MODEL \
      --dataset $DATASET \
      --num_samples $NUM_SAMPLES \
      --generation_strategy autoregressive \
      --sample False \
      --max_steps $MAX_STEPS \
      --output_dir ./logs_orig/llama3-8b-baseline

  # Early Exit Layer 8
  echo "Running early exit at layer 8..."
  torchrun benchmark.py \
      --model $MODEL \
      --dataset $DATASET \
      --num_samples $NUM_SAMPLES \
      --generation_strategy autoregressive \
      --exit_layer 8 \
      --sample False \
      --max_steps $MAX_STEPS \
      --output_dir ./logs_orig/llama3-8b-exit8

  # Early Exit Layer 16
  echo "Running early exit at layer 16..."
  torchrun benchmark.py \
      --model $MODEL \
      --dataset $DATASET \
      --num_samples $NUM_SAMPLES \
      --generation_strategy autoregressive \
      --exit_layer 16 \
      --sample False \
      --max_steps $MAX_STEPS \
      --output_dir ./logs_orig/llama3-8b-exit16

  # Early Exit Layer 24
  echo "Running early exit at layer 24..."
  torchrun benchmark.py \
      --model $MODEL \
      --dataset $DATASET \
      --num_samples $NUM_SAMPLES \
      --generation_strategy autoregressive \
      --exit_layer 24 \
      --sample False \
      --max_steps $MAX_STEPS \
      --output_dir ./logs_orig/llama3-8b-exit24

  echo "All benchmarks complete! Results in ./logs_orig/"