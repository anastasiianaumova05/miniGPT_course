# Test explanation

## Test 1 – untied embeddings use their own output matrix 

The test builds a tied and an untied model with the same seed. It checks that 
- the tied model has no lm_head; 
- the untied model has exactly 32 x 16 = 512 more parameters;
- every weight the two models share starts identical;
- lm_head receives a nonzero gradient; 
- setting lm_head to zero makes all logits zero. 

Catches: a forward pass that still uses the embedding weights instead of 'lm_head' 
Misses: whether the untied model trains better 


## Test 2 – attention cannot see the future tokens

The test runs a two-layer model on 8 random tokens, then on a copy with token 5 changed. 
Logits at positions 0 to 4 must be identical; logits starting from 5 must change

The model predicts position t from tokens up to t only; therefore, the change at position 5 can only affect position 5 and the ones after it. 

Catches: missing or reversed causal mask
Misses: a mask that is only wrong for other sequence lengths, or leaks between sequences in a batch 

## Test 3 – one train_step matches an independent calculation

The test does the following: 
- copies the model;
- computes the loss and the gradient norm of the copy independently;
- checks that the norm is above 1.0;
- runs train_Step and compares its returned loss and norm with the independent values. 

Also checks that at least one weight changed 

The test must return the loss of the batch and the gradient norm before clipping, and update the weights.

Checks: returning the clipped norm (always 1.0), or skipping backward or optimizer step.
Misses: whether gradients are cleared between steps, and the behaviour of AdamW and the learning-rate schedule over many steps. 

# Bug demonstration
Test 1 with the bug in 'bug-change.diff' (line 169 of model.py ignores lm_head)
'bug-fails.txt' shows 1 failed, 6 passed. After the fix, 'bug-fixed.txt' shows 7 passed.

