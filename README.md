# Nexora AI Lab

End-to-end language model creation, training, document Q&A, evaluation, optimization, and local API deployment platform.

## Features

- **Overview Dashboard**: Live counters, loss charts, evaluation benchmarks, host CPU/memory monitoring, and recent logs.
- **Model Creation Studio**: 10-step guided builder from dataset selection and tokenization through training, evaluation, checkpoint export, and live API publishing.
- **Dataset Management**: Upload `.txt`, `.csv`, or `.json` files, paste text directly, or load starter datasets.
- **Tokenizer Laboratory**: Train and inspect Character, Whole-Word, and Byte-Pair Encoding (BPE) tokenizers.
- **Model Training & Fine-Tuning**: Real from-scratch causal multi-head Transformer training with AdamW backpropagation, plus Full and LoRA/4-bit adapter fine-tuning and base vs. tuned output comparison.
- **RAG Development Studio**: Upload `.pdf`, `.txt`, and `.csv` documents, split into overlapping chunks, compute embeddings, search passages, synthesize grounded answers with citations, and measure Hit Rate@K / MRR.
- **Multimodal AI Studio**: Local text generation, image pixel/palette/contrast inspection, image-caption search, and audio waveform/speech tools with clear hardware requirements.
- **Model Evaluation & Optimization**: Measure validation loss, perplexity, ROUGE-1, BLEU-1, and inference latency; compress checkpoints with 8-bit/4-bit quantization, magnitude pruning, or student distillation.
- **Deployment & API Playground**: Publish live local `/api/v1/models/:id/generate` endpoints, test requests, and copy cURL snippets.
- **Security & Credentials**: Optional credential vault stored server-side with masked previews and format validation.

## Quick Start

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

## Running Tests & Build Verification

```bash
npm test
npm run lint
npm run build
```
