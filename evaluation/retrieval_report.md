# Basic vs advanced retrieval

Fixed K=5. 7/7 paired queries succeeded.
Expected sections are minimum evidence only, not exhaustive relevance judgments. Review additional retrieved sections before treating a non-match as irrelevant.
Precision denominator is fixed K; recall denominator is expected section count; MRR is reciprocal rank of first expected section.

basic: precision_at_k=0.257, recall_at_k=0.762, mrr=0.786
advanced: precision_at_k=0.314, recall_at_k=0.881, mrr=1.000

## Additional relevant sections — human review
Inspect retrieval_comparison.json and record any additional relevant sections with reasons here before final submission.
Grades in results.csv require human confirmation.
