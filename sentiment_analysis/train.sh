#!/bin/bash -e

# Checking if spaCy config exists or not
if [[ -e config.cfg ]]; then
  echo "Training Config for SpaCy found"
else
  echo "Config for SpaCy missing, exiting"
  exit 1
fi

# Exporting CUDA library path for GPU training
export LD_LIBRARY_PATH=/opt/cuda/lib64:$LD_LIBRARY_PATH

# Starting training on GPU
python -m spacy train config.cfg \
  --output ../models/sentiment_analysis \
  --paths.train ../spacy_datasets/sentiment_analysis/train.spacy \
  --paths.dev ../spacy_datasets/sentiment_analysis/validation.spacy \
  --gpu-id 0
