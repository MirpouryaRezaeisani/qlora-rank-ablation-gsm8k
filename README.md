llm-quantization-inference-bench/
├── README.md
├── requirements.txt
├── src/
│   ├── bench_latency.py     # TTFT, tokens/sec & Peak VRAM profiler
│   ├── bench_quality.py     # WikiText-2 Perplexity & ARC-Easy accuracy
│   └── visualize.py         # Pareto frontier (Speed vs. Perplexity vs. VRAM)
├── notebooks/
│   └── quant_benchmark_t4.ipynb
├── results/
│   └── quant_results.csv
└── assets/
    └── pareto_quantization.png
