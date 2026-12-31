# Reading the results after the experiment

The useful decision is which configuration to start with under a memory limit. Among these three runs, 1.7B LoRA had the lowest allocated peak. The baseline finished first. Those two observations support different choices depending on the constraint.

Three details limit stronger claims.

- The baseline's reported trainable fraction was 82%. The revised scripts record trainable parameter elements for inspection. Quantized tensors can have packed storage.
- The 8B result changes model size and quantization at once. A controlled follow-up would hold the base model, data revision and training budget fixed.
- The saved checkpoint can be the best earlier checkpoint. The last logged validation loss may describe different weights. Both metrics now have separate names.

The original scripts replaced unavailable tracking metrics with zeros. The revised reports retain missing values as null locally and omit them from external logging. No GPU runs were repeated for this review.
