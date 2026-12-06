# Assignment 1 notes

## Sources used for the model

TODO 1 (Attention.forward):
- https://github.com/karpathy/nanoGPT/blob/master/model.py
- https://www.gilesthomas.com/2025/03/llm-from-scratch-9-causal-attention
- https://livebook.manning.com/wiki/categories/llm/causal+attention

TODO 2 (Block.forward): <add sources, or "formula given in the handout">

TODO 3, 4, 5 (GPT.forward, make_targets, train_step): <add sources>

## Data and tokenizer

- Split: 1% validation (fraction 0.01), seed 0, whole documents
- Training split: 535,601 documents, 456,968,855 tokens, 1.59 GB, about 3.5 bytes per token
- Validation split: 5,440 documents, 4,507,188 tokens (about 1% of the documents)
- 0 duplicates removed
- Tokenizer: 4,096-token BPE, trained on train.txt only

## Checks on the laptop

- All 4 supplied tests pass.
- Fixed-batch check (1 layer, width 16): loss 3.50 to 0.0075 in 100 updates.
- Laptop run (2 layers, 950,912 parameters, 500 updates, mps): validation loss
  8.34 to 6.83 (2.59 bits per byte).
- Generated text after the laptop run (prompt "The purpose of a library is", seed 0):
  "The purpose of a library ise or you make it and as from in the ine for sadal in
  the an it pare. Hua's in Hanlt Tener, Helta S"

## Baseline (job 5859022, RTX 2080 Ti, float32)

- Completed: step 30518, 500,006,912 tokens, 5:00:20 elapsed.
- Final validation: loss 3.2535, 1.3446 bits per byte.
- Generated text is fluent in syntax and punctuation but has no coherent meaning and
  repeats itself ("We don't know that... We just want..."), as expected for a 28M
  model trained for about one pass over the data.

## Modification: untied input/output embeddings

- Change: the output projection gets its own weight matrix (`--tie-embeddings 0`)
  instead of reusing the token embedding. +2,097,152 parameters (4,096 x 512).
- The new matrix is created last in `GPT.__init__`, so all other weights start
  exactly as in the baseline.

## Expected effect (written before the final variant run, 6 Dec 2026)

- Prediction: the untied model's best validation bits per byte will have no meaningful difference from the tied baseline 
- Reason: Small vocabulary

## Evidence so far (laptop, 3 seeds, 500 updates, best validation bits per byte)

| Seed | Tied | Untied |
|---|---|---|
| 0 | 2.5913 | 2.5947 |
| 1 | 2.5807 | 2.5844 |
| 2 | 2.5915 | 2.5696 |

- Mean gap: untied lower by 0.005, smaller than the seed-to-seed spread, so no
  detectable difference at this scale.
- The tied seed-0 run gave 2.5913 now and 2.5936 earlier with the same seed: some
  run-to-run noise (about 0.002) on the Mac GPU.

## Bug found while testing the variant

- The first version of the untied model never used `lm_head` in `forward` (the logits
  still came from the embedding weights). Clues: identical step-0 validation loss to
  the tied model, and a diagnostic showing the logits did not change when `lm_head`
  was zeroed. Fixed in commit a8c84d2. Candidate for a test and for the required bug
  demonstration.

## Use of coding agents (draft, edit so it is true for you)

- Claude was used as a tutor: explaining each component, tensor-shape examples, and
  reviewing my code. <state exactly which functions you wrote yourself and which you
  adapted from reference code Claude showed you>
- Claude also helped with environment setup, GSC and git commands, and reading errors,
  and suggested the untied-embedding change and the diagnostic that exposed the bug above.

## To do

- [ ] Variant run on GSC (runs/a1-variant), check last line: step 30518, tokens 500006912
- [ ] Three tests in test_student.py, explanations, bug demonstration
- [ ] Back up runs/a1-variant to the Mac
- [ ] Package, upload to Hugging Face, check, copy a1-receipt.json
- [ ] README with run commands, HF link and full revision ID
- [ ] Report (max 2 pages) and plots (plot-runs)
- [ ] Email both instructors, subject "final submission: assignment 1"
