---
title: GBM-XAI Agent
emoji: 🧠
colorFrom: indigo
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# GBM-XAI Agent

**Explainable AI-Agent Framework for Gene Prioritization and Survival Prediction in Glioblastoma Using Graph Neural Networks**

Externally validated research tool (TCGA + CGGA, 342 patients) — not approved for clinical decision-making.

Tabs: Agent (questions about genes, patient profiles and the study) · Gene explorer (final leak-free candidates by
category: most robust, network-robust, MTAP-methionine hypothesis, known drivers recovered, artefacts and filtered genes;
plus the original evidence tiers for reference, explainability, external validation, live PubMed count) · Genome atlas (adjusted Cox results for 18,564 genes) ·
Patient risk (pooled recalibrated model, or the diagnosis-only model) · Validation & study.

The app contains aggregate results only, no patient-level data.

Optional LLM wording: add the Space secrets `LLM_API_KEY`, `LLM_BASE_URL` (any OpenAI-compatible endpoint) and `LLM_MODEL`.
Without them the agent answers with its built-in rule-based engine.

Data files: `app_data.json` and `gene_atlas.json` (scripts 10/13/14), `final_results.json` (final results of scripts 18-21).
Optional, for every screened gene: copy `agent_gene_xai_clean.json` (results_19) and `agent_gene_candidates_19b.json`
(results_19b) into this folder.
