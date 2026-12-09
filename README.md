<div align="center">
  <img src="assets/readme/nexora-animated-hero.svg" alt="Nexora AI Lab — animated particles, create, train, evaluate, and deploy." width="100%" />
  <br />
  <p><strong>A focused workspace for building and running language-model workflows.</strong></p>
  <p>
    <a href="https://github.com/saravanavel07/Nexoura-AI"><img src="https://img.shields.io/badge/Project-Nexora%20AI%20Lab-16C784?style=for-the-badge" alt="Nexora AI Lab" /></a>
    <img src="https://img.shields.io/badge/TypeScript-7.0-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript" />
    <img src="https://img.shields.io/badge/License-Not%20specified-64748B?style=for-the-badge" alt="License not specified" />
  </p>
</div>

## About

Nexora AI Lab is an end-to-end language-model engineering studio. It brings dataset preparation, tokenizer experiments, model training, retrieval-augmented generation (RAG), evaluation, optimization, and local API deployment into one workspace.

> **Brand note:** The README uses the project's original Nexora geometric mark from `src/components/NexoraLogo.tsx`. The animated banner is a lightweight SVG with gentle, script-free particle motion; GitHub READMEs do not allow arbitrary JavaScript or CSS animation.

## What you can do

- **Build models:** Follow a guided workflow from dataset selection and tokenization through training, evaluation, checkpoint export, and API publishing.
- **Prepare datasets:** Upload `.txt`, `.csv`, or `.json` files, paste text, or start with sample data.
- **Explore tokenizers:** Train and inspect Character, Whole-Word, and Byte-Pair Encoding (BPE) tokenizers.
- **Train and fine-tune:** Run from-scratch causal Transformer training with AdamW, or explore full and LoRA/4-bit adapter fine-tuning.
- **Build document Q&A:** Ingest PDF, TXT, and CSV documents, search overlapping chunks, and generate grounded answers with citations.
- **Work with multimodal inputs:** Inspect image properties and use the text, image, and audio tools provided by the studio.
- **Evaluate and optimize:** Review validation loss, perplexity, ROUGE-1, BLEU-1, and latency; try quantization, pruning, and distillation workflows.
- **Deploy locally:** Publish and test local model endpoints, including `/api/v1/models/:id/generate`, and copy cURL examples.
- **Monitor your workspace:** View training charts, evaluations, system resource information, and recent activity.

## Tech stack

<div align="center">
  <table>
    <tr>
      <td align="center" width="140"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/react/react-original.svg" width="56" height="56" alt="React" /><br /><strong>React 19</strong></td>
      <td align="center" width="140"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/typescript/typescript-original.svg" width="56" height="56" alt="TypeScript" /><br /><strong>TypeScript</strong></td>
      <td align="center" width="140"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/vitejs/vitejs-original.svg" width="56" height="56" alt="Vite" /><br /><strong>Vite</strong></td>
      <td align="center" width="140"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/tailwindcss/tailwindcss-original.svg" width="56" height="56" alt="Tailwind CSS" /><br /><strong>Tailwind CSS</strong></td>
    </tr>
    <tr>
      <td align="center" width="140"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/nodejs/nodejs-original.svg" width="56" height="56" alt="Node.js" /><br /><strong>Node.js</strong></td>
      <td align="center" width="140"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/express/express-original.svg" width="56" height="56" alt="Express" /><br /><strong>Express</strong></td>
      <td align="center" width="140"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/google/google-original.svg" width="56" height="56" alt="Google GenAI" /><br /><strong>Google GenAI</strong></td>
      <td align="center" width="140"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/bun/bun-original.svg" width="56" height="56" alt="Bun" /><br /><strong>Bun lockfile</strong></td>
    </tr>
  </table>
  <p><strong>Also used:</strong> Motion · Lucide React · PDF parsing with unpdf</p>
</div>

## Get started

### Requirements

- Node.js and npm
- A supported operating system for the local training and system-monitoring features

### Install and run

```bash
git clone https://github.com/saravanavel07/Nexoura-AI.git
cd Nexoura-AI
npm install
npm run dev
```

Open the local URL printed by the development server in your browser.

### Verify the project

```bash
npm test
npm run lint
npm run build
```

## API

The app exposes local API endpoints for model generation and workspace operations. For the generation endpoint, the route is:

```text
POST /api/v1/models/:id/generate
```

Start the app locally, create or publish a model in the workspace, and use the API playground to inspect request details and generate a cURL example. API availability depends on the local server and model state.

## Security and credentials

Credentials can optionally be managed in the application’s server-side vault. Keep local secrets out of source control; use an untracked `.env` file when configuring local integrations, and never commit API keys.

## Contributing

Issues and pull requests are welcome. Before opening a pull request, run the tests, type check, and production build shown above, and describe any hardware or setup requirements for your change.

---

<div align="center">
  <img src="assets/brand/nexora-logo.svg" width="48" height="48" alt="Nexora AI Lab original logo" />
  <br />
  <sub>Built with clarity · Nexora AI Lab</sub>
</div>
