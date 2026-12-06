# Model Weights License & Attribution / 模型权重许可与署名声明

## Scope

This file governs the pre-trained neural keystroke timing model weights and feature specification distributed in this repository:

- `models/rhythm-1m.onnx` (RhythmGPT-1M, 980,320 parameters, FP32)
- `models/model_spec.json`

All TypeScript, HTML, CSS, Python training/ETL scripts, and build scripts remain licensed under the MIT License ([LICENSE](LICENSE)).

## Upstream Training Datasets & Attribution

The weights in `models/rhythm-1m.onnx` were trained solely on keystroke inter-key interval (`iki_ms`) and key dwell duration (`dwell_ms`) statistics derived from the following public academic keystroke datasets:

1. **Aalto 136M Keystrokes Dataset**
   - Citation: Dhakal, V., Feit, A. M., Kristensson, P. O., & Oulasvirta, A. (2018). *Observations on Typing from 136 Million Keystrokes*. Proceedings of the 2018 CHI Conference on Human Factors in Computing Systems (CHI '18).
   - Source & Terms: [https://userinterfaces.aalto.fi/136Mkeystrokes/](https://userinterfaces.aalto.fi/136Mkeystrokes/)
   - Upstream Terms: Permitted for research and non-commercial project use with attribution.

2. **KLiCKe Corpus (Keystroke Logging in Compose & Copy Tasks)**
   - Citation: Tian, Y., Crossley, S., & Van Waes, L. — The Learning Agency Lab.
   - Source: [https://github.com/terryyutian/KLiCKe-Corpus](https://github.com/terryyutian/KLiCKe-Corpus) · [https://the-learning-agency-lab.com/learning-exchange/klicke-dataset/](https://the-learning-agency-lab.com/learning-exchange/klicke-dataset/)
   - Upstream License: CC BY 4.0.

## Redistribution & Commercial Use Notice

- Because the pre-trained weights in `models/rhythm-1m.onnx` incorporate distributions learned from the Aalto 136M Keystrokes Dataset, **use and redistribution of `models/rhythm-1m.onnx` are limited to non-commercial research and personal/educational project use with proper attribution** to the upstream authors listed above.
- **No Raw Keystroke Data Distributed**: Neither this repository nor any release archive (`release/*.zip`) contains, bundles, or redistributes any raw human keystroke logs (`data/_raw/`, `data/samples/`).
- If you require commercial deployment, retrain from scratch using commercially licensed corpora via the scripts in `ml/` or switch the extension's runtime engine to the built-in rule-based `HeuristicRhythmProvider` (`src/rhythm.ts`), which is 100% MIT-licensed with no neural weights.
