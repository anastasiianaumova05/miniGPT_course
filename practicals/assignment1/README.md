# Assignment 1 – small GPT

Fundamentals of LLMs, WS26/27 – Anastasiia Naumova 
Report: [report.pdf](report.pdf)

I trained a small GPT (4096-token BPE tokenizer, RoPE, RMSNorm) on about 500 million tokens of English web text (FineWeb).

There were two models compared with one another: 
- **Baseline model**:
Input and output embeddings tied (shared weights) 
- **Untied model**:
Embeddings were put into a separate output matrix ('lm_head')

# Models (Hugging Face)
- Repository: https://huggingface.co/nasiyamka/llm-assignment1-final
- The repository contains both models in baseline/ and variant/
- Full revision ID: `d10812f6beb5e7221ef557a14961832d639b541f`
- Upload receipt: [`a1-receipt.json`](a1-receipt.json)

# Results 
| | Baseline (tied) | Variant (untied) |
|---|---|---|
| Vocabulary size | 4,096 | 4,096 |
| Parameters | 27,795,968 | 29,893,120 |
| Total trained tokens | 500,006,912 | 500,006,912 |
| Best validation bits per byte | 1.3446 | 1.3516 |
| Full-run runtime | 17,972 s (about 4 h 59 min) | 16,568 s (about 4 h 36 min) |
| Device | NVIDIA GeForce RTX 2080 Ti, float32 | NVIDIA GeForce RTX 2080 Ti, float32 |

The untied variant had to be restarted once (job 5878288 was cancelled due to the expected time over 6 hours) and resubmitted as job 5878293.

Training and validation curve: comparison.png


# Data split
Documents were split into training and validation sets with seed 0, about 1% held out for validation. 535,601 training documents (456,968,855 tokens), and 5,440 validation documents (4,507,188 tokens) with the size of 15,733,430 bytes. No duplicates were removed. 

# How to run
All commands are run from practicals/ with its .venv activated

```sh
# 1. Environment
uv pip install -r assignment1/code/requirements.txt

# 2. Download the data
hf download idealab-cs2/fundamentals-of-llms-training-data training-data.txt source.json \
  --repo-type dataset --revision 9624da983649aa6c90f4dbb260b2b9c87de5350c --local-dir data/raw

# 3. Split documents (1% validation, seed 0), train the 4,096-token tokenizer,
#    and encode the final data
python assignment1/code/tools.py split-data --input data/raw/training-data.txt \
  --out data/a1/splits --val-fraction 0.01 --seed 0
python assignment1/code/tools.py train-tokenizer --input data/a1/splits/train.txt \
  --out data/a1/tokenizer --vocab-size 4096
python assignment1/code/tools.py prepare \
  --input data/a1/splits/train.txt --val-input data/a1/splits/val.txt \
  --out data/a1/final --tokenizer data/a1/tokenizer/tokenizer.json

# 4. Laptop check (two layers, 500 updates)
python assignment1/code/train.py --config assignment1/configs/laptop.json \
  --data data/a1/laptop --out runs/laptop-baseline --device cpu

# 5. Final runs on GSC (one RTX 2080 Ti each), submitted with Slurm from practicals/
sbatch assignment1/train.sbatch data/a1/final runs/a1-baseline
sbatch --time=10:00:00 assignment1/train.sbatch data/a1/final runs/a1-variant --tie-embeddings 0

# 6. Compare the two runs
python assignment1/code/tools.py plot-runs runs/a1-baseline runs/a1-variant --out comparison.png

# 7. Package, upload and check the models (on GSC)
python assignment1/code/tools.py submission package \
  --baseline runs/a1-baseline --variant runs/a1-variant \
  --tests assignment1/tests/test_student.py --out submissions/a1
python assignment1/code/tools.py submission upload submissions/a1 \
  --repo-id nasiyamka/llm-assignment1-final --receipt submissions/a1-receipt.json
python assignment1/code/tools.py submission check \
  --receipt submissions/a1-receipt.json --out submissions/a1-downloaded --trust-code
```

# Tests 

All three tests are in 'assignment1/tests/test_student.py' with their explanations in ['TEST_EXPLANATIONS.md'](TEST_EXPLANATIONS.md). Run all tests with: 

```sh
python -m pytest assignment1/tests -q
```
# Bug demonstration

Test 1 with the bug in [`bug-change.diff`](bug-change.diff): [`bug-fails.txt`](bug-fails.txt) shows
1 failed, 6 passed; after the fix, [`bug-fixed.txt`](bug-fixed.txt) shows 7 passed.
