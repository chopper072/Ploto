# PLOTO training data sources

## Base language modeling

The PLOTO V7 base model is trained on the project's prepared Wikipedia-derived Arabic/multilingual knowledge corpus. The exact source files and generated artifacts are recorded in the Kaggle training reports.

## Supervised instruction tuning

The instruction-tuning pipeline uses two Apache-2.0 sources:

1. **CohereLabs/aya_dataset** — human-annotated multilingual prompt/completion pairs. PLOTO filters the Arabic language codes `arb` (Standard Arabic) and `ary` (Moroccan Arabic).
   - Dataset: https://huggingface.co/datasets/CohereLabs/aya_dataset
   - Dataset card: https://huggingface.co/datasets/CohereLabs/aya_dataset
2. **CohereLabs/aya_collection_language_split — Algerian Arabic** — a separate, smaller `arq` split. Its records are template-expanded/translated rather than all being individually human-authored, so the pipeline caps its contribution and reports its source separately.
   - Dataset: https://huggingface.co/datasets/CohereLabs/aya_collection_language_split/tree/main/algerian_arabic
3. **AdaMLLab/SmolKalam — everyday conversation subset** — multi-turn Arabic dialogue. PLOTO converts each assistant turn into a training example with its preceding conversation context.
   - Dataset: https://huggingface.co/datasets/AdaMLLab/smolkalam-arabic-conversational-sft
   - The dataset card lists Apache-2.0, but notes that upstream mixture licenses should be reviewed before redistribution.

The current preparation defaults to a capped mix of Standard/Moroccan Arabic instruction pairs, up to 2,000 Algerian Arabic examples, and up to 2,000 assistant-turn examples from the SmolKalam conversation subset. Actual counts are written to `artifacts/ploto_aya_sft_data_report.json`.

## Training method

PLOTO uses supervised fine-tuning (SFT) after base language modeling. Prompt tokens are masked from the loss; the model is optimized on assistant-response tokens and the end-of-sequence token. A held-out validation split is used to select the best checkpoint.

## Important limitations

- Dataset licensing and source attribution must be preserved in any redistribution.
- A small model and a limited training run cannot be assumed to match the quality of larger general-purpose models.
- Validation loss and smoke tests do not replace human evaluation for factuality, instruction following, dialect quality, and safety.
