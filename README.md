# chatbot_arena

Baseline solution for Kaggle competition:
LLM Classification Finetuning (Chatbot Arena preference prediction)

Competition page:
https://www.kaggle.com/competitions/llm-classification-finetuning

Leaderboard:
https://www.kaggle.com/competitions/llm-classification-finetuning/leaderboard

## Current Results

### Final Solution

- Submission status: submitted
- Rank: 120 / 273
- Name: Jozef Makis
- Score: 1.04331
- Model: Fine-tuned transformer on prompt-response pairs ensembled with XGBoost, LightGBM and CatBoost

- Hybrid ensemble blending deep text and tabular predictions
- Fine-tuned DeBERTa-v3 handles deep semantic text processing
- XGBoost, LightGBM, CatBoost ensemble processes tabular data