# Text eval: reference metrics

Computed by `reference_metrics.py` with sacrebleu 2.6.0 from the result CSVs (31 Japanese passages with hand-written gold English).

| Run | n | chrF++ | BLEU | Check pass | Judge (0-1) | Jaccard | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `20260522_110230_qwen25vl3b` | 31 | 37.3 | 13.2 | 71.0% | 0.597 | 0.314 | 2.73 s |
| `20260522_110230_qwen3vl2b` | 31 | 38.3 | 14.1 | 93.5% | 0.677 | 0.322 | 1.33 s |
| `20260522_111314_qwen3vl2b_namefix` | 31 | 38.7 | 14.1 | 83.9% | 0.714 | 0.317 | 1.33 s |
| `20260522_112407_qwen3vl2b_glossary` | 31 | 40.8 | 15.2 | 96.8% | 0.708 | 0.347 | 1.34 s |
| `20260522_113228_qwen25vl3b_glossary` | 31 | 39.0 | 14.2 | 93.5% | 0.627 | 0.336 | 2.68 s |
| `20260522_113228_qwen3vl2b_glossary` | 31 | 40.8 | 15.2 | 96.8% | 0.722 | 0.347 | 1.52 s |

# Image eval (13 comic pages sent straight to the VLM)

| Run | n | Check pass | Judge (0-1) | Mean latency |
|---|---:|---:|---:|---:|
| `20260522_114435_qwen25vl3b` | 13 | 61.5% | 0.558 | 2.00 s |
| `20260522_114435_qwen3vl2b` | 13 | 69.2% | 0.553 | 2.67 s |
