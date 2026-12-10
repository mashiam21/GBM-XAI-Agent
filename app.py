# -*- coding: utf-8 -*-
"""
GBM-XAI Agent - Python / Gradio version
"Explainable AI-Agent Framework for Gene Prioritization and Survival Prediction in Glioblastoma
 Using Graph Neural Networks"

Needs, in the same folder:  app_data.json  and  gene_atlas.json  (web_bundle from scripts 10/13/14)
and final_results.json (final leak-free results: scripts 18-21). Optional, for every screened gene:
agent_gene_xai_clean.json (results_19) and agent_gene_candidates_19b.json (results_19b).

Run on your PC  :  python app.py            -> opens http://127.0.0.1:7860
Public link now :  python app.py --share    -> temporary *.gradio.live link (72 h)
Permanent link  :  upload this folder to a Hugging Face Space (see README.md)

Answers are rule-based from the study results. Optional LLM mode: set the environment variables
LLM_API_KEY, LLM_BASE_URL (any OpenAI-compatible endpoint, e.g. https://api.openai.com/v1 or
https://api.groq.com/openai/v1) and LLM_MODEL. The LLM only rephrases retrieved study facts.
"""
import os
import re
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DISCLAIMER = ("Externally validated research tool (TCGA + CGGA, 342 patients) — not approved for "
              "clinical decision-making.")
TITLE = ("Explainable AI-Agent Framework for Gene Prioritization and Survival Prediction in "
         "Glioblastoma Using Graph Neural Networks")

# ======================================================================
# DATA
# ======================================================================
with open(os.path.join(HERE, "app_data.json"), encoding="utf-8") as fh:
    APP = json.load(fh)
with open(os.path.join(HERE, "gene_atlas.json"), encoding="utf-8") as fh:
    _AT = json.load(fh)
ATLAS = {r[0]: dict(zip(_AT["columns"], r)) for r in _AT["rows"]}
REPORT = {r["gene"]: r for r in APP["report"]}
CGGA = {r["gene"]: r for r in APP.get("external_validation", {}).get("cgga_genes", [])}
COX41 = pd.DataFrame(APP.get("cox_shortlist", []))
MODELS = {"After treatment (pooled model, recalibrated)": APP["risk_model"]}
if "risk_model_diagnosis" in APP:
    MODELS["At diagnosis (age, sex, IDH, MGMT only)"] = APP["risk_model_diagnosis"]


def _load_opt(name):
    f = os.path.join(HERE, name)
    if os.path.isfile(f):
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


FINAL = _load_opt("final_results.json")
FG = FINAL.get("genes", {})
XAI_CLEAN = _load_opt("agent_gene_xai_clean.json").get("genes", {})          # results_19 (optional)
CAND_19B = _load_opt("agent_gene_candidates_19b.json").get("genes", {})      # results_19b (optional)
CATEGORIES = ["Most robust candidate", "Network-robust candidate",
              "Knowledge-based hypothesis (MTAP-methionine salvage)", "Known GBM driver recovered",
              "Not robust to the network (literature/database edges)", "Artefact (STRING v12.0 CDKN2A link)", "Filtered"]

# results not stored in app_data.json (scripts 14-15)
GENE_NOTES = {
    "XIAP": "XIAP methylation was the top TCGA hit (HR 2.20/SD, driven by women), but it did NOT replicate in the "
            "independent CGGA methylation cohort (glioblastoma HR 1.35, 0.63-2.91; no sex-specific effect), and "
            "the TCGA methylation test showed no excess over a shuffled-gene null. Treat it as an exploratory, "
            "TCGA-only finding.",
    "JUN": "JUN expression (TCGA HR 1.42/SD) did NOT replicate in CGGA (HR 1.11, one-sided p = 0.085; same "
           "direction only).",
}
GENE_NOTES.update({
    "XIAP": "XIAP methylation was the top TCGA hit (HR 2.20/SD, driven by women) and it survives correction for the "
            "HM27/HM450 array platform (ComBat HR 2.15, p = 0.0005; sex x XIAP p = 0.024), so it is not a platform "
            "artefact. It did NOT replicate in the independent CGGA methylation cohort (glioblastoma HR 1.35, "
            "0.63-2.91; no sex-specific effect). Treat it as an exploratory, TCGA-only finding.",
    "HOXA9": "Protective HOXA9 methylation was the most robust TCGA methylation finding (HR 0.56/SD, unchanged after "
             "platform correction, genome-wide q = 0.02). A pre-specified replication in CGGA methyl_159 failed: "
             "HR 1.15 (0.73-1.83), opposite direction, with 90% power to detect the TCGA effect. Heterogeneity "
             "I2 = 86%; random-effects HR 0.78 (0.39-1.58). Methylation was not linked to lower HOXA9 expression in "
             "TCGA (rho +0.13). Not replicated.",
    "MAT2A": "MAT2A is scored through MTAP, which is co-deleted with CDKN2A at 9p21. MAT2A is an established "
             "synthetic-lethal target in MTAP-deleted cancers, so this is a biologically coherent hypothesis. It "
             "depends on curated pathway (database) links and does not hold on the strict experiments + "
             "co-expression network, so it is a knowledge-based hypothesis, not a network-robust finding.",
    "MTAP": "MTAP is a co-deletion passenger of CDKN2A (0.2 Mb, phi 0.76) and was filtered from the candidates; "
            "it is the route by which MAT2A, SMS, SRM, UPP1 and GDA are prioritized.",
})
for _g in ("FGF12", "MRPS24", "STX8", "WDR16"):
    GENE_NOTES[_g] = ("This TCGA methylation hit is an array-platform artefact: after HM27/HM450 correction it "
                      "changed direction or became numerically unstable when platform was adjusted for (script 20).")
for _g in ("ARF1", "ARF3", "ARF4", "ARFIP2", "CYTH1", "CYTH2", "GGA1", "GGA3"):
    GENE_NOTES[_g] = ("Ranked highly only because of a direct CDKN2A link scored 0.71-0.98 in STRING v12.0 that was "
                      "lowered below 0.7 or removed in STRING v12.5; treated as a network artefact.")
REPL_OVERRIDE = {"XIAP": "no (methylation cohort)", "JUN": "no (direction only)", "HOXA9": "no (methylation cohort)"}


def describe(col, x):
    return {"age": f"age {x:g}", "sex_male": "male" if x >= 0.5 else "female",
            "no_radiation": "no radiotherapy" if x >= 0.5 else "radiotherapy received",
            "no_tmz": "no temozolomide" if x >= 0.5 else "temozolomide received",
            "idh1_or_gcimp": "IDH-mutant" if x >= 0.5 else "IDH-wildtype",
            "mgmt_stp27_prob": "MGMT methylated" if x >= 0.5 else "MGMT unmethylated"}.get(col, f"{col}={x:g}")


FACTS = {
    "prioritization": "Gene prioritization (leak-free): a graph attention network (GAT) on the 18,564-gene STRING "
        "network, trained on IntOGen drivers from non-TCGA, non-CNS cohorts and without mutation features, reaches "
        "AUPRC 0.172 (6.1x chance) vs 0.111 for a neighbour-driver rule and 0.056 without the graph; 0.136 (4.9x) "
        "on a strict experiments + co-expression network. The original circular design (TCGA mutation features and "
        "partly TCGA-derived labels) had overstated it (0.211-0.273). Drivers far from known drivers, and CNS-only "
        "drivers, are recovered only near chance.",
    "candidates": "Final candidates: after removing known drivers (CDK6, MDM4, CDKN2B, SOX2 recovered without "
        "training), amplicon/co-deletion passengers, housekeeping and hub genes, and checking robustness on the "
        "strict network, the candidates form two modules: DNA-replication licensing / cell cycle downstream of "
        "CDKN2A-CDK4/6-RB (MCM2, MCM10, CDC6, CDC7, CDC45, ORC5, CDK2, CCNE1, E2F1, AURKA, AURKB) and AP-1 / stress "
        "signaling (JUN, FOS, EGR1, ETS1, CEBPB, MAPK14). Most robust: JUN, IGF2BP2, UCHL1, ETS1, HUWE1. Only 39% "
        "of candidates hold on the strict network. Literature support beyond study bias: CMH OR 2.18, p = 0.026.",
    "mtap": "MTAP-methionine salvage hypothesis: MAT2A, SMS, SRM, UPP1 and GDA are prioritized through MTAP, which "
        "is co-deleted with CDKN2A. MAT2A is a known synthetic-lethal target in MTAP-deleted cancers. The link "
        "rests on curated pathway edges, so it is a knowledge-based hypothesis rather than a network-robust finding.",
    "artefacts": "Artefacts removed: ARF-family genes (ARF1/3/4, ARFIP2, CYTH1/2, GGA1/3) ranked highly only through "
        "CDKN2A links in STRING v12.0 that were revised away in v12.5; GAPDH, ACTB, ACTR2 (housekeeping); SRC, CDK1, "
        "HDAC1, CDC42 (hubs); MTAP, KLHL9, PIP4K2C, DDIT3, COL1A2 and MYC-amplicon genes (passengers).",
    "survival": "Survival: graph neural networks overfit (about 12,200 weights for ~59 deaths per fold). Sized to 10 "
        "events per variable, no gene, pathway, GAT-gene or graph feature beat a random-gene control, in TCGA "
        "(clinical Cox C 0.626) or in the pooled 342 patients (clinical Cox C 0.630; all molecular additions -0.006 "
        "to -0.019). The only gain is non-linear modelling of the clinical variables (random survival forest +0.012, "
        "better in 80% of folds).",
    "validation": "External validation: the TCGA clinical model replicated in CGGA (218 patients; C 0.609, "
        "log-rank p = 0.0006). The pooled model (342 patients, 3 datasets) gives leave-one-dataset-out C 0.638 / "
        "0.609 / 0.684; optimism-corrected C 0.633. No molecular survival finding replicated: JUN (HR 1.11), XIAP "
        "methylation (1.35) and HOXA9 methylation (1.15, pre-specified, 90% power) all failed in CGGA.",
    "methylation": "Methylation: the HM27/HM450 array platform was not related to survival (adjusted HR 1.13, "
        "p = 0.30). XIAP and HOXA9 survived platform correction in TCGA but did not replicate externally. "
        "Correction removed the genome-wide excess of methylation hits (4.9% -> 0.0% over a shuffled-gene null; FDR "
        "< 0.1 hits 39 -> 7); FGF12, MRPS24, STX8 and WDR16 were platform artefacts.",
    "model": "Pooled risk model hazard ratios: no temozolomide 2.24, IDH-mutant 0.53, age 1.020 per year, "
        "MGMT methylated 0.81 (not significant). Recalibrated by the mean out-of-dataset calibration slope "
        "(0.88). IDH-wildtype only (WHO 2021 definition, 295 patients): C 0.58-0.65 and the same hazard ratios. "
        "A diagnosis-only model (age, sex, IDH, MGMT) reaches C 0.602 vs 0.639.",
    "calibration": "Calibration: 12-month predictions agree with observed survival within ~0.08 in every risk "
        "quintile; at 24 months the model is optimistic for TCGA. Decision-curve analysis: the full model beats "
        "treat-all and treat-none for 12-month risk thresholds 0.15-0.75 (prognostic use only).",
    "subtypes": "Verhaak subtypes (ClaNC840 centroid classifier; 79% agreement with the published TCGA calls, "
        "kappa 0.71): Mesenchymal has the shortest median survival (pooled 12.7 vs 17.5 months for Proneural), "
        "but subtype adds no information to the clinical model (LRT p = 0.29; IDH-wildtype p = 0.38).",
    "xai": "Explainability (leak-free GAT): drivers and candidates alike are scored ~90% through their network "
        "neighbourhood (own-data share 12% vs 11%); CDKN2A is the most influential neighbour of most candidates, "
        "and homozygous-deletion frequency carries 41% of neighbour attribution. The explanations are faithful "
        "(removing the top 5 attributed neighbours changes the score 34x more than random neighbours) but "
        "node-level attributions are mostly structural (randomization test rho 0.84). The earlier claim that known "
        "drivers are recognized by their own data was an effect of the circular mutation feature (EGFR 82% -> 29%). "
        "For survival, exact SHAP ranks no temozolomide > MGMT > age > IDH > radiotherapy > sex; SHAP-suggested "
        "interactions were not confirmed by Cox tests.",
    "inflation": "Genome-wide caution: with gene values shuffled, the adjusted Cox test still gives ~8-11% p < 0.05 "
        "(not 5%) at n = 124, so genome-wide FDRs are optimistic; after platform correction methylation shows no "
        "excess over this null.",
}


def fmt(v, d=2):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:.2g}" if abs(v) < 0.001 and v != 0 else f"{v:.{d}f}"


# ======================================================================
# GENES
# ======================================================================
def gene_card(gene):
    g = (gene or "").strip().upper()
    if not g:
        return "Type a gene symbol."
    a, r = ATLAS.get(g), REPORT.get(g)
    if a is None and r is None:
        return f"**{g}** is not among the {len(ATLAS):,} genes of the study network."
    out = [f"### {g}"]
    f, x19, c19 = FG.get(g), XAI_CLEAN.get(g), CAND_19B.get(g)
    if f or x19 or c19:
        rk = (f or {}).get("rank") or (c19 or {}).get("rank") or (x19 or {}).get("rank")
        adj = (f or {}).get("rank_degree_adjusted") or (c19 or {}).get("rank_degree_adjusted")
        cat = (f or {}).get("category") or (c19 or {}).get("class") or (x19 or {}).get("class") or ""
        lines = [f"**Final leak-free prioritization:** {cat}" + (f" ({f['filter_reason']})" if f and f.get("filter_reason") else "")]
        if rk:
            lines.append(f"rank {rk} among non-training genes" + (f" · degree-adjusted rank {adj}" if adj else "")
                         + (" (degree-sensitive)" if adj and adj > 100 else ""))
        if f and f.get("rank_strict_network"):
            rs = f["rank_strict_network"]
            lines.append(f"strict network (experiments + co-expression only): rank {rs:,} -> "
                         + ("**holds**" if rs <= 500 else "does not hold"))
        tier = (f or {}).get("tier") or (c19 or {}).get("tier")
        if tier:
            lines.append(f"tier {tier}")
        own = (f or {}).get("own_share") or (x19 or {}).get("own_share")
        nb = (f or {}).get("top_neighbours") or (x19 or {}).get("top_1hop_neighbours")
        if own is not None:
            lines.append(f"explanation: {100 * float(own):.0f}% of the score from the gene's own data; most influential "
                         f"neighbours {str(nb).replace(';', ', ') if nb else '—'}")
        if x19 and x19.get("gnnexplainer_partners"):
            lines.append(f"GNNExplainer partners {str(x19['gnnexplainer_partners']).replace(';', ', ')}")
        out.append(" · ".join(lines[:1]) + ("\n\n" + " · ".join(lines[1:]) if len(lines) > 1 else ""))
    if a:
        top = 100 * a["rank"] / len(ATLAS)
        out.append(f"**Original GAT (before the leakage fix; superseded):** rank {a['rank']:,} of {len(ATLAS):,} "
                   f"(top {top:.1f}%), score {fmt(a['score'], 3)}; IntOGen driver: {'yes' if a['driver'] else 'no'}.")
    if r:
        flag = " (downgraded: not replicated externally)" if g in REPL_OVERRIDE else ""
        out.append(f"**Original evidence tier:** {r['tier']}{flag} · literature: {r.get('n_gbm', '?')} glioblastoma papers "
                   f"({r.get('evidence_class', '')}).")
        if r.get("themes"):
            out.append(f"**Themes:** {r['themes']}")
        if r.get("pathways"):
            out.append(f"**Pathways:** {r['pathways']}")
        if r.get("xai_own_share") not in (None, "") and not (f or x19):
            out.append(f"**Explainability (original model):** {100 * float(r['xai_own_share']):.0f}% of the GAT score from the "
                       f"gene's own data; key neighbours {r.get('xai_top_neighbours') or '—'}; GNNExplainer "
                       f"partners {r.get('gnnexplainer_partners') or '—'}.")
        if r.get("key_sentence"):
            out.append(f"**Literature example:** {r['key_sentence']}")
    if a:
        tbl = ["**TCGA survival (adjusted Cox, HR per SD; FDR genome-wide):**", "", "| data | HR | p | FDR |", "|---|---|---|---|"]
        for lab, k in (("expression", "e"), ("copy number", "c"), ("methylation", "m"), ("mutation", "u")):
            if a.get(f"{k}_hr") is not None:
                tbl.append(f"| {lab} | {fmt(a[f'{k}_hr'])} | {fmt(a[f'{k}_p'], 3)} | {fmt(a[f'{k}_fdr'])} |")
        out.append("\n".join(tbl))
    c = CGGA.get(g)
    if c:
        out.append(f"**External validation of expression (CGGA RNA-seq, {c.get('n', '?')} patients):** HR {fmt(c.get('CGGA_HR'))} vs "
                   f"TCGA {fmt(c.get('TCGA_HR'))} → replicated: **{c.get('replicated')}**.")
    if g in GENE_NOTES:
        out.append(f"**Note:** {GENE_NOTES[g]}")
    out.append("_A high GAT rank means driver-like and network-central, not that the gene predicts survival._")
    return "\n\n".join(out)


def final_table(category):
    rows = []
    for g, d in FG.items():
        if category != "All" and d.get("category") != category:
            continue
        rs = d.get("rank_strict_network")
        rows.append({"gene": g, "category": d.get("category"), "rank": d.get("rank"),
                     "degree-adjusted rank": d.get("rank_degree_adjusted"),
                     "strict-network rank": rs, "holds": ("yes" if rs and rs <= 500 else ("no" if rs else "")),
                     "own-data share": fmt(d.get("own_share")),
                     "GBM papers": "" if d.get("n_gbm_papers") is None else int(d["n_gbm_papers"]),
                     "note": d.get("filter_reason", "")})
    df = pd.DataFrame(rows)
    return df.sort_values("rank", na_position="last") if len(df) else df


def gene_table(tier_filter):
    rows = []
    for r in APP["report"]:
        if tier_filter != "All" and not str(r["tier"]).startswith(tier_filter):
            continue
        rows.append({"gene": r["gene"], "tier": r["tier"], "GAT rank": r["gat_rank"], "GBM papers": r.get("n_gbm"),
                     "survival data": r.get("cox_data_type"), "HR": fmt(r.get("cox_HR")), "p": fmt(r.get("cox_p"), 3),
                     "CGGA": REPL_OVERRIDE.get(r["gene"], CGGA.get(r["gene"], {}).get("replicated", ""))})
    return pd.DataFrame(rows)


def atlas_search(text):
    q = (text or "").strip().upper()
    if not q:
        return pd.DataFrame()
    hits = [g for g in ATLAS if g.startswith(q)][:50] if len(q) < 6 else [g for g in ATLAS if q in g][:50]
    rows = []
    for g in hits:
        a = ATLAS[g]
        rows.append({"gene": g, "GAT rank": a["rank"], "driver": "yes" if a["driver"] else "",
                     "expr HR": fmt(a["e_hr"]), "expr FDR": fmt(a["e_fdr"]), "CNA HR": fmt(a["c_hr"]),
                     "CNA FDR": fmt(a["c_fdr"]), "meth HR": fmt(a["m_hr"]), "meth FDR": fmt(a["m_fdr"])})
    return pd.DataFrame(rows)


def pubmed_count(gene):
    g = (gene or "").strip().upper()
    if not g:
        return ""
    try:
        import requests
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        n = {}
        for lab, term in (("all", f"{g}[tiab]"), ("glioblastoma", f"{g}[tiab] AND glioblastoma[tiab]")):
            r = requests.get(url, params={"db": "pubmed", "term": term, "retmode": "json"}, timeout=10)
            n[lab] = int(r.json()["esearchresult"]["count"])
        link = f"https://pubmed.ncbi.nlm.nih.gov/?term={g}%5Btiab%5D+AND+glioblastoma%5Btiab%5D"
        return f"Live PubMed: **{n['glioblastoma']:,}** glioblastoma papers, {n['all']:,} in total. [Open search]({link})"
    except Exception as err:
        return f"PubMed not reachable ({type(err).__name__})."


# ======================================================================
# RISK
# ======================================================================
def risk(model_name, age, sex, radio, tmz, idh, mgmt):
    m = MODELS[model_name]
    vals = {"age": None if age in (None, "") else float(age),
            "sex_male": {"Male": 1.0, "Female": 0.0}.get(sex),
            "no_radiation": {"Given": 0.0, "Not given": 1.0}.get(radio),
            "no_tmz": {"Given": 0.0, "Not given": 1.0}.get(tmz),
            "idh1_or_gcimp": {"Mutant": 1.0, "Wildtype": 0.0}.get(idh),
            "mgmt_stp27_prob": {"Methylated": m.get("mgmt_meth", 1.0), "Unmethylated": m.get("mgmt_unmeth", 0.0)}.get(mgmt)}
    lp, contrib, used = 0.0, [], []
    for i, c in enumerate(m["cols"]):
        x = vals.get(c)
        filled = x is None
        if filled:
            x = m["median_fill"][i]
        t = m["beta"][i] * (x - m["mu"][i]) / m["sd"][i]
        lp += t
        contrib.append((describe(c, x) + (" (unknown)" if filled else ""), t))
        used.append(describe(c, x) + (" (unknown → cohort value)" if filled else ""))
    times, H0 = np.asarray(m["times"]), np.asarray(m["H0"])

    def S(month):
        k = np.searchsorted(times, month, side="right") - 1
        return 1.0 if k < 0 else float(np.exp(-H0[k] * np.exp(lp)))
    curve = np.exp(-H0 * np.exp(lp))
    med = times[np.argmax(curve <= 0.5)] if (curve <= 0.5).any() else None
    cuts = m["lp_cuts"]
    group = "Low" if lp < cuts[0] else ("Intermediate" if lp < cuts[1] else "High")
    pct = float(np.searchsorted(np.asarray(m["lp_quantiles"]), lp)) if m.get("lp_quantiles") else None
    return {"lp": lp, "group": group, "percentile": pct, "S": {t: S(t) for t in (6, 12, 24, 36)},
            "median": med, "contrib": contrib, "used": used, "curve": (times, curve), "model": m}


def risk_view(model_name, age, sex, radio, tmz, idh, mgmt):
    r = risk(model_name, age, sex, radio, tmz, idh, mgmt)
    s = r["S"]
    md = [f"### Risk group: **{r['group']}**",
          f"Estimated survival: **6 months {100 * s[6]:.0f}%** · **12 months {100 * s[12]:.0f}%** · "
          f"**24 months {100 * s[24]:.0f}%** · 36 months {100 * s[36]:.0f}%",
          f"Predicted median survival: **{r['median']:.1f} months**" if r["median"] else "Median survival not reached in the data.",
          f"Risk score (linear predictor) {r['lp']:+.3f}" + (f" — higher than {r['percentile']:.0f}% of the cohort" if r["percentile"] is not None else ""),
          "**Inputs used:** " + "; ".join(r["used"]),
          f"_{r['model'].get('note', '')}_",
          f"⚠️ {DISCLAIMER} Treatment inputs describe therapy already received; the model estimates prognosis "
          "and must not be used to choose treatment."]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    t, c = r["curve"]
    m = r["model"]
    ax[0].step(np.r_[0, m["km_t"]], np.r_[1, m["km_s"]], where="post", color="#999", ls="--", label="whole cohort (Kaplan-Meier)")
    ax[0].step(np.r_[0, t], np.r_[1, c], where="post", color="#b8383b", lw=2, label="this patient")
    ax[0].set_xlim(0, 60)
    ax[0].set_ylim(0, 1)
    ax[0].set_xlabel("months")
    ax[0].set_ylabel("overall survival")
    ax[0].legend(frameon=False, fontsize=8)
    labs = [l for l, _ in r["contrib"]][::-1]
    v = [x for _, x in r["contrib"]][::-1]
    ax[1].barh(labs, v, color=["#b8383b" if x > 0 else "#2a78b5" for x in v])
    ax[1].axvline(0, color="black", lw=0.8)
    ax[1].set_title("contribution vs. average patient (red raises risk)", fontsize=9)
    ax[1].tick_params(labelsize=8)
    plt.tight_layout()
    return "\n\n".join(md), fig


# ======================================================================
# AGENT
# ======================================================================
def parse_profile(q):
    ql = q.lower()
    age = re.search(r"(\d{2})\s*(?:-?\s*(?:years?|yrs?|yo|y/o|year-old))", ql)
    p = {"age": float(age.group(1)) if age else None,
         "sex": "Female" if re.search(r"\b(woman|female|lady|she|her)\b", ql) else ("Male" if re.search(r"\b(man|male|he|his)\b", ql) else "Unknown"),
         "radio": "Not given" if re.search(r"(no|without|did not receive|didn't receive)\s+(radio|radiation|rt\b)", ql) else ("Given" if re.search(r"radio|radiation|\brt\b|chemoradi", ql) else "Unknown"),
         "tmz": "Not given" if re.search(r"(no|without|did not receive|didn't receive)\s+(tmz|temozolomide|chemo)", ql) else ("Given" if re.search(r"tmz|temozolomide|chemoradi|stupp", ql) else "Unknown"),
         "idh": "Mutant" if re.search(r"idh[\s-]*(1\s*)?(mutant|mutated|mut\b)", ql) else ("Wildtype" if re.search(r"idh[\s-]*(1\s*)?(wild|wt)", ql) else "Unknown"),
         "mgmt": "Unmethylated" if re.search(r"mgmt[\s\w-]*unmethyl|unmethylated mgmt", ql) else ("Methylated" if re.search(r"mgmt[\s\w-]*methyl|methylated mgmt", ql) else "Unknown")}
    p["diagnosis"] = bool(re.search(r"at diagnosis|before treatment|newly diagnosed|untreated", ql))
    return p


def genes_in(q):
    toks = set(re.findall(r"\b[A-Z][A-Z0-9-]{1,9}\b", q.upper()))
    stop = {"IDH", "MGMT", "TMZ", "GBM", "WHO", "CGGA", "TCGA", "GNN", "GAT", "AI", "XAI", "SHAP", "HR", "OS", "RT", "AND",
            "THE", "FOR", "WHAT", "IS", "OF", "IN", "TO", "ARE", "CNA", "PPI", "DNA", "RNA", "ME", "MY", "IT", "DO", "CAN",
            "HOW", "WHY", "ON", "BY", "VS", "ANY", "NO", "YES", "OR", "AN", "AS", "AT", "BE", "IF", "SO", "WE", "ITS"}
    gs = [t for t in toks if t in ATLAS and t not in stop]
    if re.search(r"\bmgmt\b", q.lower()) and not re.search(r"methyl|status|risk|patient", q.lower()):
        gs.append("MGMT")
    return sorted(set(gs))


def rule_answer(q):
    ql = q.lower()
    parts = []
    gs = genes_in(q)
    profile = parse_profile(q)
    wants_risk = re.search(r"risk|surviv|prognos|how long|life expectancy|patient|year", ql) and \
        (profile["age"] is not None or re.search(r"woman|man|female|male", ql))
    if wants_risk:
        name = list(MODELS)[1] if profile["diagnosis"] and len(MODELS) > 1 else list(MODELS)[0]
        r = risk(name, profile["age"], profile["sex"], profile["radio"], profile["tmz"], profile["idh"], profile["mgmt"])
        s = r["S"]
        up = [l for l, v in r["contrib"] if v > 0.02]
        down = [l for l, v in r["contrib"] if v < -0.02]
        parts.append(f"**Risk estimate ({name}):** {r['group']} risk; survival 12 months **{100 * s[12]:.0f}%**, "
                     f"24 months **{100 * s[24]:.0f}%**" + (f"; median {r['median']:.1f} months" if r["median"] else "") +
                     f".\n\nRaises risk vs. the average patient: {', '.join(up) or '—'}. Lowers risk: {', '.join(down) or '—'}.\n\nInputs: " +
                     "; ".join(r["used"]) + f"\n\n⚠️ {DISCLAIMER} It estimates prognosis and must not be used to choose treatment.")
    for g in gs[:3]:
        parts.append(gene_card(g))
    topics = [("subtype|verhaak|mesenchymal|proneural|classical|neural", "subtypes"),
              ("prioriti|rank|driver|gat\\b|graph attention|leak|circular", "prioritization"),
              ("candidate|top gene|final list|robust|novel gene|which genes", "candidates"),
              ("mtap|mat2a|methionine|synthetic.leth|9p21", "mtap"),
              ("artefact|artifact|arf|passenger|housekeeping|hub", "artefacts"),
              ("methyl|platform|hm27|hm450|hoxa9|combat|batch", "methylation"),
              ("external|cgga|validat|replicat|generali", "validation"),
              ("c-index|accuracy|performance|model|hazard|predictor|recalibrat|idh-wild|who 2021", "model"),
              ("calibrat|decision curve|net benefit|dca", "calibration"),
              ("explain|shap|xai|gnnexplainer|interpret", "xai"),
              ("omics|gnn|deep learning|genes add|multi-omics|survival prediction", "survival"),
              ("inflation|false positive|fdr|multiple testing|null", "inflation")]
    for pat, key in topics:
        if re.search(pat, ql) and not (key in ("model", "methylation") and wants_risk):
            parts.append(FACTS[key])
    if re.search(r"pathway|enrich|biolog", ql):
        e = APP["enrichment"].get("shortlist_41") or []
        parts.append("**Shortlist enrichment (top terms):** " + "; ".join(f"{x['term']} (FDR {fmt(x['FDR'], 3)})" for x in e[:6]))
    if re.search(r"treat|should .*(get|take|receive)|which therapy|recommend", ql):
        parts.append("I can't give treatment recommendations. Please discuss treatment with the treating oncology team.")
    if not parts:
        parts.append("I can help with: **genes** (e.g. *Tell me about JUN*, *Is XIAP validated?*), **patient risk** "
                     "(e.g. *60-year-old woman, radiotherapy and TMZ, IDH-wildtype, MGMT methylated*; add *at diagnosis* for "
                     "the pre-treatment model), and **study results** (prioritization, external validation, subtypes, "
                     "explainability, calibration).")
    return "\n\n".join(parts)


def llm_answer(q, history):
    key, base, model = os.environ.get("LLM_API_KEY"), os.environ.get("LLM_BASE_URL"), os.environ.get("LLM_MODEL")
    if not (key and base and model):
        return None
    import requests
    context = rule_answer(q) + "\n\nSTUDY FACTS:\n" + "\n".join(f"- {v}" for v in FACTS.values())
    system = (f"You are GBM-XAI Agent, the assistant of the study '{TITLE}'. Answer ONLY from the CONTEXT. Never invent "
              "genes, numbers or references. Never give treatment advice. For any patient risk estimate repeat the "
              f"disclaimer: '{DISCLAIMER}'. Use plain English and American spelling, about 200 words.")
    msgs = [{"role": "system", "content": system}]
    for m in history[-6:]:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
            msgs.append({"role": m["role"], "content": str(m["content"])})
    msgs.append({"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {q}"})
    try:
        r = requests.post(base.rstrip("/") + "/chat/completions", headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "messages": msgs, "temperature": 0.2}, timeout=60)
        return r.json()["choices"][0]["message"]["content"]
    except Exception:
        return None


def agent_reply(q, history):
    return llm_answer(q, history or []) or rule_answer(q)


# ======================================================================
# STUDY TAB
# ======================================================================
def study_markdown():
    rm = APP["risk_model"]
    lodo = rm.get("performance", {}).get("leave_one_dataset_out", [])
    t = "\n".join(f"| {x['held_out']} | {x['n_test']} | {x['C']:.3f} | {x['calibration_slope']:.2f} |" for x in lodo)
    grp = APP.get("external_validation", {}).get("cgga_frozen_model_groups", [])
    g = "\n".join(f"| {x['group']} | {x['n']} | {x['median_OS_months']} | {x['observed_S12']:.2f} | {x['observed_S24']:.2f} |" for x in grp)
    md = [f"## {TITLE}", f"**{DISCLAIMER}**",
          "### Key findings", *[f"- {v}" for v in FACTS.values()],
          "### Pooled clinical model, leave-one-dataset-out", "| held-out cohort | patients | C-index | calibration slope |",
          "|---|---|---|---|", t,
          "### TCGA model frozen and applied to CGGA (218 patients)", "| risk group | patients | median OS (months) | observed S12 | observed S24 |",
          "|---|---|---|---|---|", g]
    return "\n".join(md)


def dca_plot():
    d = pd.DataFrame(APP.get("model_extensions", {}).get("decision_curve", []))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    if len(d):
        ax.plot(d["threshold"], d["NB_full"], color="#b8383b", lw=2, label="full model (after treatment)")
        if "NB_baseline_only" in d:
            ax.plot(d["threshold"], d["NB_baseline_only"], color="#2a78b5", lw=2, label="diagnosis-only model")
        ax.plot(d["threshold"], d["net_benefit_treat_all"], color="#999", ls="--", label="treat all")
        ax.axhline(0, color="black", lw=0.8, label="treat none")
        ax.set_ylim(-0.05, max(0.35, d["NB_full"].max() + 0.02))
    ax.set_xlabel("risk threshold (death within 12 months)")
    ax.set_ylabel("net benefit")
    ax.set_title("Decision curve (out-of-dataset predictions)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    return fig


# ======================================================================
# USER INTERFACE
# ======================================================================
def build_ui():
    import gradio as gr
    major = int(gr.__version__.split(".")[0])
    msg_format = major >= 5 or (major == 4 and int(gr.__version__.split(".")[1]) >= 40)
    try:
        demo = gr.Blocks(title="GBM-XAI Agent")
    except TypeError:
        demo = gr.Blocks()
    with demo:
        gr.Markdown(f"# GBM-XAI Agent\n**{TITLE}**\n\n<small>{DISCLAIMER}</small>")
        with gr.Tab("Agent"):
            if major >= 6:
                chat = gr.Chatbot(height=460)
            elif msg_format:
                chat = gr.Chatbot(height=460, type="messages")
            else:
                chat = gr.Chatbot(height=460)
            box = gr.Textbox(placeholder="Ask about a gene, a patient profile, or the study…", show_label=False)
            gr.Examples(["Tell me about JUN", "Is XIAP methylation validated?",
                         "60-year-old woman, radiotherapy and TMZ given, IDH-wildtype, MGMT methylated",
                         "65 year old man at diagnosis, IDH wildtype, MGMT unmethylated",
                         "Do Verhaak subtypes add prognostic value?", "How well does the GAT prioritize driver genes?"],
                        inputs=box)
            clear = gr.Button("Clear")

            def respond(q, hist):
                hist = hist or []
                if not q.strip():
                    return "", hist
                if msg_format:
                    ans = agent_reply(q, hist)
                    hist = hist + [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
                else:
                    ans = agent_reply(q, [])
                    hist = hist + [[q, ans]]
                return "", hist
            box.submit(respond, [box, chat], [box, chat])
            clear.click(lambda: [], None, chat)

        with gr.Tab("Gene explorer"):
            with gr.Row():
                gsel = gr.Dropdown(sorted(REPORT), label="Prioritized gene (104 reported)", value="JUN")
                gfree = gr.Textbox(label="…or any gene symbol", placeholder="e.g. EGFR")
            gout = gr.Markdown(gene_card("JUN"))
            pm_btn = gr.Button("Live PubMed count")
            pm_out = gr.Markdown()
            gsel.change(gene_card, gsel, gout)
            gfree.submit(gene_card, gfree, gout)
            pm_btn.click(lambda a, b: pubmed_count(b or a), [gsel, gfree], pm_out)
            if FG:
                gr.Markdown("**Final leak-free candidates** (scripts 18-19b + strict-network check)")
                fcat = gr.Radio(["All"] + CATEGORIES, value="Most robust candidate", label="Category")
                ftab = gr.Dataframe(final_table("Most robust candidate"), interactive=False)
                fcat.change(final_table, fcat, ftab)
            gr.Markdown("**Original evidence tiers** (before the leakage fix; kept for reference)")
            tier = gr.Radio(["All", "Tier 1", "Tier 2", "Tier 3", "Tier 4", "Excluded"], value="Tier 2", label="Evidence tier")
            tab = gr.Dataframe(gene_table("Tier 2"), interactive=False)
            tier.change(gene_table, tier, tab)

        with gr.Tab("Genome atlas"):
            gr.Markdown(f"Clinically adjusted Cox results for all {len(ATLAS):,} network genes in TCGA. "
                        "FDR is genome-wide. Note: at n = 124 the test is anti-conservative (~8% p < 0.05 under the null).")
            q = gr.Textbox(label="Gene symbol or prefix", placeholder="e.g. HOXA or XIAP")
            at = gr.Dataframe(interactive=False)
            q.submit(atlas_search, q, at)

        with gr.Tab("Patient risk"):
            with gr.Row():
                with gr.Column(scale=1):
                    mdl = gr.Radio(list(MODELS), value=list(MODELS)[0], label="Model")
                    age = gr.Number(value=60, label="Age (years)")
                    sex = gr.Radio(["Female", "Male", "Unknown"], value="Female", label="Sex")
                    rad = gr.Radio(["Given", "Not given", "Unknown"], value="Given", label="Radiotherapy received")
                    tmz = gr.Radio(["Given", "Not given", "Unknown"], value="Given", label="Temozolomide received")
                    idh = gr.Radio(["Wildtype", "Mutant", "Unknown"], value="Wildtype", label="IDH status")
                    mg = gr.Radio(["Methylated", "Unmethylated", "Unknown"], value="Methylated", label="MGMT promoter")
                    go = gr.Button("Estimate", variant="primary")
                with gr.Column(scale=2):
                    rmd = gr.Markdown()
                    rplot = gr.Plot()
            ins = [mdl, age, sex, rad, tmz, idh, mg]
            go.click(risk_view, ins, [rmd, rplot])
            mdl.change(lambda m: (gr.update(interactive="diagnosis" not in m), gr.update(interactive="diagnosis" not in m)),
                       mdl, [rad, tmz])

        with gr.Tab("Validation & study"):
            gr.Markdown(study_markdown())
            gr.Plot(dca_plot())
    return demo


if __name__ == "__main__":
    build_ui().launch(share="--share" in sys.argv, inbrowser="--no-browser" not in sys.argv)
