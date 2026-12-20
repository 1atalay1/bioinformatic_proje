================================================================================================
 Reverse Engineering Gene Regulatory Networks from Single-Cell Foundation Models:
 Do scGPT and Geneformer Learn Gene Regulation?
================================================================================================
 Term report: deliverables/CENG461_Report.pdf          Slides: deliverables/CENG461_Slides.pdf
 Data: the simulated data sets are shipped in data/benchmark/; the real BEELINE data and the model weights are
 downloaded by scripts/download_real_data.py (sources and links: section 6).  How to run: sections 3 and 6.


0. READ THIS FIRST - THE TWO PARTS OF THE PROJECT
------------------------------------------------------------------------------------------------
  PART A - REAL MODELS, REAL DATA  (results_official/, section 5R and 6)
    The RELEASED scGPT "whole-human" (12 layers, d=512) and Geneformer V1-10M (6 layers, d=256) checkpoints were
    run on the seven real BEELINE scRNA-seq data sets (hESC, hHep, mDC, mESC, mHSC-E, mHSC-GM, mHSC-L) against
    their reference networks (cell-type ChIP-seq, non-specific ChIP-seq, STRING, mESC lofgof): 22 runs on a Colab
    GPU (notebooks/colab_real_models.ipynb), together with the classical methods on the same gene panel and with
    untrained copies of both models as controls.  This part answers the project question
        "does the released scGPT / Geneformer model contain regulatory knowledge?"
    Results: results_official/analysis/REPORT_official.txt (figures in results_official/analysis/figures/).

  PART B - MINI MODELS, SIMULATED DATA  (results/, section 5)
    A controlled benchmark with known ground truth: small models with the scGPT / Geneformer architectures and
    training objectives ("scGPT-mini", "Geneformer-mini": d_model=64, 2 layers, pretrained on ~12k simulated
    cells) on the six BEELINE synthetic networks (LI, LL, CY, BF, BFC, TF), the four BEELINE curated Boolean
    models (GSD, HSC, mCAD, VSC; simulated with a re-implementation of the BoolODE protocol - the GSD reference
    equals BEELINE's: 79/79 edges and signs) and SERGIO DS1/DS2 with added technical noise.  It answers
        "does the attention / in-silico-perturbation machinery of a transformer trained with these objectives
         recover regulation, and under which conditions (cells, dropout, network type)?"
    Do not quote the mini-model numbers as results for the released models.

  Where the results come from: results/ is produced by "python run_all.py", results_official/ by the
  notebook (scripts/run_official_fm.py + scripts/analyze_official.py).


1. QUESTION AND DESIGN
------------------------------------------------------------------------------------------------
Gene regulatory networks (GRNs) say which transcription factors (TFs) control which target genes.  They cannot
be observed directly and are inferred from expression data.  Single-cell foundation models (scGPT, Geneformer)
are transformers pretrained on millions of cells; it has been suggested that they implicitly learn gene-gene
regulation.  We "reverse engineer" such models in two ways and compare with classical inference:

   (1) ATTENTION      : attention that a target gene's token pays to a TF's token  (averaged over cells,
                        heads and layers; primary read-out fixed a priori; variants reported as ablations)
   (2) PERTURBATION   : switch a TF off in silico and measure what changes in the other genes
                        - scGPT-style    : TF value -> 0, change of the predicted values of hidden genes
                        - Geneformer-style: delete the TF token from the rank-value encoded cell, cosine shift
                                           of the contextual embeddings of the other genes
   (3) CLASSICAL      : Pearson, Spearman, mutual information, GENIE3, GRNBoost2
   (4) HYBRID         : GNN on foundation-model embeddings + classical priors (supervised link prediction)

Evaluation: BEELINE protocol - TF->gene pairs (no self loops) are ranked; AUROC, AUPR, AUPR ratio (AUPR /
edge density), early-precision ratio (EPR); statistics across data sets with Friedman + Nemenyi, pairwise
Wilcoxon with Holm correction, bootstrap CIs.

Controls:
   * RANDOM-INIT control  - the same transformer, never trained.  A read-out that does not beat it has not
                            learned anything from data.
   * SCRATCH vs PRETRAINED - trained only on the data set vs pretrained on OTHER replicates of the same
                            networks (leave-replicate-out, so evaluated cells are never seen) vs pretrained +
                            fine-tuned.
   * DEV / TEST SPLIT     - the few hyper-parameters (training length) were looked at on development data sets
                            (replicate 99) that are not part of the benchmark; the early-stopping criterion is
                            the self-supervised validation loss; reference networks are never used for training.
   * RANDOM baseline      - average over 50 random score matrices per data set.


2. PROJECT LAYOUT
------------------------------------------------------------------------------------------------
 run_all.py                    one-command pipeline (stages: data, pretrain, main, controls, randinit, sweep, hybrid,
                               rescore, analysis; optional: large)
 configs/default.yaml          all settings of the full benchmark;  configs/quick.yaml = few-minute smoke test
 grnfm/
   data/boolode_sim.py         BoolODE-style simulator (Boolean rules -> Hill ODE/SDE -> cells) + ground truth
   data/boolean_models/        the 10 Boolean model files (rules) published with BEELINE/BoolODE
   data/datasets.py            GRNDataset, BEELINE-format I/O, SERGIO noise model, real-BEELINE loader
   data/preprocess.py          normalisation, scGPT value binning, Geneformer rank-value encoding
   baselines/classical.py      Pearson, Spearman, MI, GENIE3, GRNBoost2          [Osman]
   evaluation/metrics.py       AUROC, AUPR, AUPR ratio, EPR, random baseline     [Osman]
   models/scgpt_model.py       scGPT architecture + loader for official checkpoints           [Emir]
   models/geneformer_model.py  Geneformer (BERT) factory, tokenizer with Geneformer dictionaries [Emir]
   models/pretrain.py          corpus encoding, pretraining/fine-tuning loops                  [Emir]
   models/official.py          adapters that run released checkpoints through the same read-outs [Emir]
   grn/attention.py            attention-based GRN extraction                                  [Emir]
   grn/perturbation.py         in silico perturbation GRN extraction                           [Emir]
   grn/embeddings.py           gene embeddings from the models (hybrid node features)          [Emir]
   grn/device.py               CPU / CUDA / MPS device helpers                                 [Emir]
   data/orthologs.py           mouse -> human gene symbols (MGI 1:1 orthologs)                 [Osman]
   hybrid/gnn.py               hybrid GNN (dense GCN, residual edge decoder, leave-family-out)  [Bilge]
   analysis/stats.py           Friedman / Nemenyi / Wilcoxon-Holm / bootstrap                  [Bilge]
   analysis/interpret.py       error taxonomy, motif recall, hubs, mutual-inhibition switches  [Bilge]
   analysis/interactive.py     self-contained interactive network explorer (HTML)              [Bilge]
   analysis/figures.py, report.py   figures and the plain-text results report
   pipeline.py                 orchestration (multiprocessing)
 scripts/run_official_fm.py    run REAL scGPT / Geneformer checkpoints on any data set
 scripts/download_real_data.py fetches real BEELINE data + weights + orthologs (needs internet)
 scripts/run_official_gnn.py   hybrid GNN on the real runs (released-model embeddings + classical priors)
 scripts/analyze_official.py   tables, tests, figures and network explorer from the real-model runs
 notebooks/colab_real_models.ipynb   runs the released models on all real data sets on a Colab GPU
 app/demo_app.py               demo web app (Streamlit): results on real data, predicted networks, live run
 app/live_run.py               the app's live run: trains a scGPT-mini on one simulated data set and scores it
 deliverables/                 term report (CENG461_Report.pdf) and slides (CENG461_Slides.pdf)
 tests/                        40 unit / integration tests (pytest)
 data/benchmark/               every simulated data set (BEELINE format: ExpressionData.csv, refNetwork.csv, TFs.csv, ...)
 results/                      part B: RESULTS.txt (all tables+statistics), figures/*.png, *.csv, interactive_network.html
 results_official/             part A: <run>_metrics.csv / _runinfo.json per data set x network, logs/, analysis/
                               (REPORT_official.txt, figures, interactive_network_real.html); the large score
                               matrices, saved panels and step cache stay on Google Drive (not in git)


3. INSTALL AND RUN
------------------------------------------------------------------------------------------------
   py -3.11 -m venv venv                           # Windows; Linux/macOS: python3.11 -m venv venv
   venv\Scripts\activate                           # Linux/macOS: source venv/bin/activate
   pip install -r requirements.txt                 # CPU-only torch is enough
   python -m pytest -q tests                       # 40 tests, 9-20 min depending on the machine
   python run_all.py --quick                       # smoke test, a few minutes, writes to /tmp/grn_quick
   python run_all.py                               # full benchmark (about 1.5-2 h on 4 CPU cores)
   python run_all.py --stage analysis              # rebuild tables/figures/report from saved results
   python run_all.py --stage large rescore analysis   # optional 400-gene scalability case study (~30 min, 1 core)
Build the environment with an interpreter from the supported range (3.10-3.12) and keep it activated: a bare
"python" or "streamlit" runs under whatever Python owns that name on PATH, which may be a newer version with no
transformers installed.
Open results/interactive_network.html in a browser for the interactive network explorer.

Demo web app (live class demo; reads the shipped results, no GPU or internet needed):
   pip install -r requirements.txt                 # includes streamlit and transformers
   python -m streamlit run app/demo_app.py         # opens http://localhost:8501
Start it from the activated venv of section 3, or name the interpreter (Windows: py -3.11 -m streamlit run
app/demo_app.py).  A bare "streamlit" runs under whatever Python owns it on PATH; if that interpreter has no
transformers, pages 1-2 still work but page 3 stops with "ModuleNotFoundError: No module named 'transformers'".
Three pages: (1) Results on real data - the 16 methods by AUROC or early precision and the paired tests of the
released models against their untrained copies and GENIE3; (2) Predicted networks - the top edges of a method on a real
data set, reference edges marked, with the well-known TFs; (3) Live run - trains a scGPT-mini from scratch on a
simulated data set (default HSC_r0_c1000, 1000 steps) and scores its attention and knock-out read-outs against its
untrained copy, Pearson, Spearman and GENIE3: 3-5 min on a laptop CPU, plus about 2 min the first time page 3 is
opened (importing transformers).  Measured AUROC on HSC with 1000 steps (torch 2.9.1): GENIE3 0.731, trained
knock-out 0.717, Spearman 0.677, Pearson 0.676, trained attention 0.647, untrained copies 0.546 / 0.486, random
0.527.  The run repeats exactly on the same install, but the two trained read-outs move by a few points across torch
builds (an earlier build gave 0.741 / 0.639), so read the ordering rather than the third decimal: both trained
read-outs beat their untrained copies, and GENIE3 stays competitive.  Fewer steps are not enough (300 steps: the
model scores below its untrained copy).  Same run on the command line:
python app/live_run.py HSC_r0_c1000 1000
(SERGIO's clean DS1/DS2 files are only needed to REGENERATE the SERGIO data sets: git clone
 https://github.com/PayamDiba/SERGIO and set SERGIO_DATA=<clone>/data_sets.  The generated data sets are shipped.)


4. WHAT EACH PART DOES (details)
------------------------------------------------------------------------------------------------
4.1 Data (Osman)
   BoolODE-style simulation: for every gene an mRNA x and a protein p;  dx = (m f(p) - l_x x)dt + noise,
   dp = (r x - l_p p)dt + noise;  f is the Hill-type regulation function derived from the Boolean rule (every
   subset of regulators is a term; its weight is the rule's truth value).  One random time point of every
   trajectory is one cell.  Reference network = every regulator named in the rule, sign from the rule.
   Main benchmark: 10 networks x 3 independent replicates x 1000 cells + SERGIO DS1 x 3 (noisy counts) = 33 data
   sets.  Sweeps: 4 networks x 2 replicates x cells {100,250,500,1000,2000} and dropout {0,.3,.5,.7}.
   Normalisation: log1p (simulated expression) / library-size normalisation + log1p (SERGIO counts).

4.2 Models (Emir)
   scGPT-mini    gene-token embedding + continuous value encoder (binned values), post-norm transformer,
                 expression decoder; objective: hide 15-60% of the genes' values, predict them.
   Geneformer-mini  BERT encoder over the cell's genes sorted by decreasing median-normalised expression;
                 objective: masked-gene prediction; random gene omission as augmentation (prevents the
                 "missing token by elimination" shortcut that arises when all cells contain the same genes).
   Regimes       random (untrained control) | scratch | pretrained (3 leave-replicate-out folds) | pretrained+ft.

4.3 Hybrid GNN (Bilge)
   Nodes = genes; features = scGPT-mini + Geneformer-mini gene embeddings (mean contextual embedding over cells) +
   expression statistics.  Graph = unsupervised kNN graph from the consensus of GENIE3/GRNBoost2/Pearson/MI ranks.
   Two GCN layers.  Decoder: logit(i->j) = MLP(classical edge scores of the pair) + MLP([source | target |
   source*target]); the node pathway ends in a zero-initialised layer, so the hybrid starts as the classical-prior model
   and the embeddings can only add a correction (early stopping on a held-out network decides how much is kept).
   Supervised, evaluated by LEAVE-FAMILY-OUT transfer: within one replicate index (one pretraining fold, so all
   embeddings share one space) the model is trained on the other network families and applied to the held-out one; one
   other family is used for early stopping; predictions are averaged over 3 initialisations.  (Pair-level cross-validation
   was tried first and abandoned: on 5-19-gene networks node identity leaks through the labels and the estimate is biased
   against true edges.)
   Ablations: prior_only, fm_only, graph_only, hybrid, and hybrid with RANDOM-INIT embeddings (control).
   Because it uses labels of other networks it is a supervised method and not comparable in "difficulty" to the
   unsupervised ones.

4.4 Statistics and interpretation (Bilge)
   See results/RESULTS.txt sections 2-6: Friedman + Iman-Davenport, Nemenyi critical-difference diagram,
   pairwise Wilcoxon (Holm), one-sided tests against the random baseline, error taxonomy of the top-k edges
   (true / reversed / indirect / distal / upstream / co-regulated), recall per motif (sign, feedback loop, hub),
   mutual-inhibition switches of the curated networks.


5R. RESULTS, PART A - RELEASED MODELS ON REAL BEELINE DATA (full report: results_official/analysis/REPORT_official.txt)
------------------------------------------------------------------------------------------------
22 runs = 7 data sets x reference networks (ChIP-seq, Non-specific ChIP-seq, STRING for every data set; lofgof for
mESC).  Genes per data set: significant TFs + 500 most variable genes, restricted to the common panel (genes known to
both models): hESC 846, hHep 918, mDC 723, mESC 936, mHSC-E 667, mHSC-GM 593, mHSC-L 503 genes; 383-1071 cells.
Every method is scored on the same panel and the same TF -> gene pairs.  Mean over runs [95% CI].  The networks of one
data set share its cells and the models' scores, so the 22 runs are NOT independent: CIs resample whole data sets and
tests are over the 7 data sets (mean of their runs; the smallest possible two-sided p with 7 data sets is 0.016).

5R.1 Headline (AUROC, chance 0.5 | AUPR ratio, chance 1 | EPR, chance 1 | within-TF AUROC)
     scGPT attention (released)       0.599 [0.567-0.636] | 1.97 | 2.62 | 0.605   <- best AUROC, best Friedman rank
     GENIE3                           0.577 [0.546-0.611] | 2.04 | 2.83 | 0.561   <- best AUPR ratio and EPR
     scGPT perturbation (released)    0.565               | 1.45 | 1.93 | 0.542
     Mutual information / Pearson / Spearman   0.558 / 0.556 / 0.556 | 2.00-2.03 | 2.70-2.78 | 0.524-0.533
     TF expression only (null)        0.558               | 1.22 | 1.04 | 0.500
     Geneformer attention (released)  0.542               | 1.14 | 0.94 | 0.522
     GRNBoost2                        0.536               | 1.54 | 2.47 | 0.521
     Geneformer perturbation (rel.)   0.511               | 1.06 | 1.25 | 0.502
     untrained copies                 scGPT attn 0.495, scGPT pert 0.508, Geneformer attn 0.523, Geneformer pert 0.490
     Friedman over the 7 data sets p = 6.6e-07 (10 methods), Nemenyi CD = 5.12; average ranks: scGPT attention 1.00 (best
     on every data set), GENIE3 2.43, scGPT perturbation 4.29, MI 5.29, Spearman 5.43, Pearson 5.57, Geneformer
     attention 5.71, GRNBoost2 7.14, Geneformer perturbation 8.57, random 9.57.  (With 7 data sets Nemenyi is very
     conservative; the pairwise tests in 5R.2 compare the top methods.)  Precision of the top-20 edges: scGPT attention
     0.41, GENIE3 0.38.

5R.2 Released weights vs controls (paired Wilcoxon over the 7 data sets, AUROC unless stated; wins = data sets)
     scGPT attention   vs its untrained copy  +0.104, 7/7, p = 0.016   -> learned in pretraining
                       vs GENIE3              +0.022, 7/7, p = 0.016 (within-TF AUROC +0.044, 7/7, p = 0.016)
                       EPR vs GENIE3          2.62 vs 2.83, 4/7, p = 0.94 (no difference at the top of the list)
     scGPT perturbation vs its untrained copy +0.058, 7/7, p = 0.016;  vs GENIE3 -0.012, 1/7, p = 0.031
     Geneformer attention vs its untrained copy +0.019, 5/7, p = 0.30   -> no evidence of learned regulation
     Geneformer perturbation vs its untrained copy AUROC 5/7, p = 0.11; EPR 5/7, p = 0.078 -> no evidence either
     (Over the 22 runs the same tests give smaller p values, e.g. Geneformer perturbation EPR p = 0.008; they treat
      the runs as independent and are too optimistic.)

5R.3 By reference network (mean AUROC: scGPT attention | GENIE3 | best other)
     ChIP-seq (cell type)   0.542 | 0.515 | Geneformer attention untrained 0.546 - all methods near chance
     Non-specific ChIP-seq  0.567 | 0.568 | scGPT perturbation 0.562
     STRING                 0.696 | 0.656 | MI 0.630 - scGPT attention beats GENIE3 on 7/7 data sets (p = 0.016)
     lofgof (mESC only)     0.548 | 0.519 | scGPT perturbation 0.601 (best)
     Mouse runs score higher than human runs for every method (scGPT attention 0.618 vs 0.549).

5R.4 Reading the result
     * scGPT (released whole-human weights) carries information about TF -> target relations that its untrained copy
       does not have; its attention ranks targets at least as well as GENIE3 on the same cells and is clearly better
       WITHIN each TF (which targets of a TF are real), while GENIE3 is as good or better at the very top of the list.
     * The signal is strongest against STRING (functional/protein associations), weak against cell-type ChIP-seq -
       the attention reflects co-function / co-expression knowledge more than cell-type-specific binding.
     * Geneformer V1-10M shows no read-out that beats its untrained copy in AUROC.
     * Confound: on mHSC ChIP-seq the "TF expression only" null predictor reaches up to 0.742 (mHSC-GM): highly
       expressed TFs have many reference targets.  Within-TF AUROC removes this effect and is reported for that reason.
     * Supervised use (5R.5): a GNN on the released embeddings predicts edges between genes never labelled in
       training better than on untrained embeddings (7/7 data sets), again mostly STRING-type; it does not
       significantly beat the attention read-out.

5R.5 Hybrid GNN on the real runs (results_official/hybrid/, section 7 of REPORT_official.txt; 21 runs, lofgof has none)
     Protocol (scripts/run_official_gnn.py, --gene-folds 3): leave-one-data-set-out per network (trained on 5 data
     sets, early stopping on a 6th, scores the 7th) AND gene-disjoint: genes are split into 3 folds by their human
     symbol (mouse genes via the MGI orthologs, so one gene has one fold everywhere).  For fold k the model is trained
     and early-stopped only on pairs whose regulator AND target lie outside fold k and scores the held-out data set's
     pairs whose regulator AND target lie in fold k, so no scored gene was ever labelled in training.  GENIE3, scGPT
     attention, Pearson and the TF-expression null are scored on exactly these pairs ('[GNN test pairs]', about 1/3
     of all pairs).  41% of a held-out data set's reference edges are also reference edges of another data set
     (shared_pos_frac, 3-83%) - the labels the first run could memorise.

     Mean over the 21 runs [95% CI, data sets resampled]      AUROC               | within-TF AUROC | EPR
       hybrid (embeddings + prior graph + classical scores)  0.611 [0.581-0.641] | 0.629           | 3.83
       embeddings only (fm_only)                             0.615 [0.580-0.650] | 0.626           | 3.66
       embeddings + prior graph                              0.619 [0.580-0.656] | 0.631           | 3.82
       hybrid with the UNTRAINED models' embeddings          0.553 [0.536-0.571] | 0.547           | 1.98
       classical edge scores only (prior_only)               0.555 [0.529-0.588] | 0.550           | 2.23
       scGPT attention        [GNN test pairs]               0.595 [0.566-0.631] | 0.613           | 2.62
       GENIE3                 [GNN test pairs]               0.575 [0.548-0.606] | 0.562           | 2.84
       TF expression only     [GNN test pairs]               0.556 [0.516-0.598] | 0.500           | 1.07

     Paired over the 7 data sets (AUROC unless stated):
       hybrid vs untrained-embedding hybrid    +0.057, 7/7, p = 0.016   (within-TF +0.082, 7/7, p = 0.016)
       hybrid vs GENIE3 (same pairs)           +0.035, 6/7, p = 0.031   (EPR 3.83 vs 2.84, 7/7, p = 0.016)
       hybrid vs scGPT attention (same pairs)  +0.015, 5/7, p = 0.30    (EPR 3.83 vs 2.62, 6/7, p = 0.078)
       hybrid vs embeddings only               -0.004, 3/7, p = 0.81    -> the classical scores add nothing
     By network (AUROC: hybrid | untrained-embedding hybrid | scGPT attention | GENIE3, same pairs):
       cell-type ChIP-seq   0.508 | 0.504 | 0.543 | 0.515   (TF-expression null 0.554) - no gain
       Non-specific         0.605 | 0.564 | 0.558 | 0.567
       STRING               0.719 | 0.592 | 0.684 | 0.644   (hybrid vs GENIE3 7/7, p = 0.016; vs scGPT attention 6/7,
                                                              p = 0.16)
     Reading:
       * The fix worked: the untrained-embedding hybrid fell from 0.711 (first run) to 0.553, the level of the
         classical scores alone - gene identities can no longer be memorised.
       * The RELEASED embeddings carry information that transfers to genes never labelled in training: +0.06 AUROC
         over the untrained embeddings on 7/7 data sets (unlike the mini models on simulated data, 5.7).  As for the
         attention read-out (5R.4) it is STRING-type (co-function) knowledge; on cell-type ChIP-seq nothing beats the
         TF-expression null.
       * Within-target AUROC (ranking the regulators of one target) gains less: hybrid vs untrained-embedding hybrid
         +0.022, 5/7, p = 0.16.  Part of the gain may be gene-level ("which genes have many partners") rather than
         pair-specific.
       * The supervised GNN is better than GENIE3 on the same pairs and has a denser top list (EPR), but it does not
         significantly beat the plain scGPT attention read-out, which needs no labels.
     First run (superseded, kept for the record): without the gene split the hybrid reached 0.734 and the untrained-
     embedding hybrid 0.711 (classical scores only 0.563).  Non-specific ChIP-seq and STRING are one network per
     species and mHSC-E/GM/L share one ChIP-seq network, so any gene-specific node feature - even an untrained model's
     embedding - let the GNN memorise which genes are reference hubs; the gain was absent on the four cell-type
     ChIP-seq networks that occur in one data set only (hESC, hHep, mDC, mESC).
     tests/test_official_adapters.py::test_gene_disjoint_gnn_does_not_memorise_shared_labels reproduces the effect:
     shared network + embeddings that only identify the gene -> AUROC 0.92 without the split, ~0.45-0.50 with it.


5. RESULTS, PART B - MINI MODELS ON SIMULATED DATA (key numbers; full tables in results/RESULTS.txt)
------------------------------------------------------------------------------------------------
All numbers: 33 data sets (30 BoolODE simulations + 3 SERGIO DS1 replicates), mean over data sets, 95% bootstrap CI
over data sets in results/RESULTS.txt.  "mini" = the small models trained here (section 0, part B).  Pretrained = pretrained on
OTHER replicates (leave-replicate-out).

5.1 Headline (mean AUROC | mean AUPR ratio | Friedman average rank by AUROC; 1 = best of 10 methods)
      scGPT-mini perturbation (pretrained)     0.728 | 2.43 | 2.6
      GENIE3                                   0.702 | 2.37 | 3.1
      scGPT-mini attention    (pretrained)     0.684 | 2.27 | 4.3
      Spearman                                 0.662 | 1.99 | 4.6
      Mutual information                       0.653 | 2.11 | 5.1
      Pearson                                  0.642 | 2.20 | 5.1
      GRNBoost2                                0.613 | 1.92 | 6.4
      Geneformer-mini attention (pretrained)   0.535 | 1.27 | 7.5
      Geneformer-mini perturbation (pretrained)0.524 | 1.25 | 7.8
      Random baseline                          0.502 | 1.21 | 8.4
   Friedman test: p = 3e-23 (AUROC), Nemenyi critical difference 2.36 -> scGPT-mini perturbation, GENIE3 and scGPT-mini
   attention are NOT significantly different from each other.  Pairwise Wilcoxon/Holm: scGPT-mini perturbation vs GENIE3
   p = 0.05 (uncorrected), 0.10 (Holm).  Everything except the two Geneformer-mini read-outs is better than chance
   (Holm p <= 0.001); the Geneformer-mini read-outs are not distinguishable from chance (Holm p = 1).
   => In this controlled setting a transformer trained with scGPT's objective does encode regulatory dependencies that
      can be read out, on par with the best classical method; it does not clearly beat it.  The Geneformer-style
      model recovers nothing (see 5.6 for likely reasons).

5.2 Controls (is it learning, or is it an artefact of the read-out?)
   * Untrained transformer (average of 5 random initialisations): AUROC 0.50 (scGPT attention) / 0.52 (scGPT
     perturbation) -> the scGPT-mini read-outs above are due to learning.  The untrained Geneformer-style deletion
     read-out is SYSTEMATICALLY BELOW chance (0.44): deleting a token shifts the positions of all lower-ranked genes,
     which creates structure unrelated to regulation.  Raw Geneformer-style perturbation scores therefore need a null
     correction.
   * Training regime (mean AUROC, scGPT attention / perturbation):  random 0.50/0.52, from scratch 0.67/0.70,
     pretrained 0.68/0.73, pretrained+fine-tuned 0.69/0.74.  Pretraining helps perturbation (+0.029, Wilcoxon p = 0.005
     uncorrected over the 33 data sets; p = 0.04 over the 11 networks), not attention (+0.017, p = 0.65).  Fine-tuning adds nothing significant.
   * Data-matched classical control: GENIE3 run on exactly the cells the pretrained models saw (other replicates of
     the same network) scores 0.699 (0.702 on the evaluated cells); scGPT-mini perturbation still leads it by +0.029 (p = 0.017
     uncorrected), scGPT-mini attention does not (-0.014, p = 0.78).  So most of the "pretrained" advantage over classical
     methods on the evaluated cells is explained by the amount of data, not by an emergent skill.
   * Node-level confound in SERGIO DS1: a predictor that only knows the mean expression of the TF reaches pooled AUROC
     0.83 / AUPR ratio 2.46 on DS1 (hub TFs are the highly expressed ones), more than any real method.  On DS1 only the
     within-TF AUROC (ranking the targets of one TF) is informative: GENIE3 0.63, Pearson 0.60, Geneformer-mini attention
     0.59, scGPT-mini perturbation 0.59, scGPT-mini attention 0.52.  On the 30 BoolODE sets the same null predictors are
     near chance (pooled AUROC 0.48-0.50; only TF-expression on the curated networks reaches 0.59) and the ranking of methods is unchanged (without DS1: scGPT-mini perturbation 0.722, scGPT-mini
     attention 0.700, GENIE3 0.691, Spearman 0.667, MI 0.667, Pearson 0.644, GRNBoost2 0.613; Geneformer-mini ~0.51-0.53).
     Within-TF AUROC over all 33 sets: scGPT-mini perturbation 0.731, GENIE3 0.728, Spearman 0.687, scGPT-mini attention
     0.677, MI 0.672, Pearson 0.667, GRNBoost2 0.628, Geneformer-mini 0.505/0.508.

5.3 Attention vs perturbation, and read-out choices (scGPT-mini, pretrained, AUROC)
   attention target-query -> TF-key, mean of layers and heads (primary read-out) 0.684 | last layer only 0.626 |
   TF-query -> target-key 0.656 | symmetric 0.690 | masked-target variant 0.693 | in-silico perturbation 0.728.
   The last layer alone (the choice in the scGPT paper) is the worst attention read-out here; averaging layers helps.

5.4 Under which conditions? (sweeps over 4 networks x 2 replicates; mean AUROC)
   * Number of evaluated cells 100/250/500/1000/2000: classical methods improve with more cells (GENIE3 0.69 -> 0.74,
     Pearson 0.67 -> 0.70); pretrained scGPT-mini read-outs are flat (~0.74-0.75 from 100 cells on) because their
     knowledge comes from pretraining, not from the evaluated cells; scGPT-mini trained from scratch needs >= 250 cells
     (0.655 at 100 cells, 0.71-0.74 from 250).  Geneformer-mini stays at 0.51-0.55.
   * Dropout 0/30/50/70%: scGPT-mini pretrained read-outs 0.745/0.744/0.739/0.729 (attention), GENIE3 0.725/0.726/0.727/
     0.706 - all degrade only mildly; Geneformer-mini and the correlation methods are flat or slightly higher.
   * By data-set kind: curated Boolean models are harder than the synthetic networks for every method (GENIE3 0.60 vs
     0.75; scGPT-mini perturbation 0.64 vs 0.78).

5.5 Biological / topological reading of the top-k predicted edges (k = #true edges; mean share, %)
                                       true  reversed  indirect(2 hops)  distal(3+)  upstream  co-regulated  unrelated
     GENIE3                            45.2    28.1        9.3              8.9         3.9        1.9         2.7
     scGPT-mini perturbation           46.3    28.0        8.5              7.8         5.0        1.9         2.5
     scGPT-mini attention              41.4    22.0       14.3             10.9         5.1        1.8         4.5
     Pearson                           36.5    25.9       12.5             12.0         7.7        1.8         3.4
     Geneformer-mini attention         29.4    13.0       20.3             29.5         5.1        0.4         2.4
     Random                            27.5    14.2       19.3             31.4         3.1        0.0         4.5
   A quarter of the confident predictions of every informative method are REVERSED edges (right pair, wrong direction):
   co-expression and attention-type evidence is intrinsically weak about direction.  Recall by edge sign: co-expression
   recovers activations (Pearson 49%) much better than repressions (16%); scGPT-mini attention recovers repressions
   (36%) about as well as activations (40%); scGPT-mini perturbation: repressions 33%, activations 49%.  The mutual-inhibition switches of the
   curated networks (e.g. Gata1 -| Pu1 in HSC, Nkx2.2 -| Pax6 in VSC) are listed with their rank percentiles per method in
   RESULTS.txt section 6; no method resolves the direction of both arms reliably.  (Hub recovery was not reliable on
   5-19-gene networks and is not interpreted.)

5.6 Why does the Geneformer-style model fail here?  (hypotheses, not tested separately)
   (a) 5-19 genes: after rank-value encoding every cell is a permutation of the same few tokens, absolute expression
   levels are lost; (b) attention of a BERT with learned absolute positions is dominated by position, not gene identity;
   (c) deletion read-out artefact (5.2).  With 2048-gene real cells these arguments weaken - the real Geneformer needs to
   be tested with the real weights (section 6).

5.7 Hybrid GNN (supervised, leave-family-out transfer: trained on the other 9-10 networks of the same replicate/pretraining
    fold, applied to the held-out network; AUROC)
      classical priors only (edge-score MLP)           0.688   (GENIE3 alone: 0.702)
      hybrid = priors + FM embeddings + prior graph    0.660
      hybrid with RANDOM-init embeddings (control)     0.643
      embeddings + prior graph, no edge scores         0.558
      embeddings only                                  0.542
   The foundation-model embeddings do not add transferable information: hybrid vs hybrid-with-random-embeddings
   +0.017 (p = 0.58), hybrid vs priors-only -0.027 (p = 0.05, Holm 0.11).  Embedding-only models are barely above chance.
   Reasons are probably the tiny embedding model, 9-10 training networks, and gene embeddings that are specific to a
   network.  (A first version evaluated by pair-level cross-validation on each network gave AUROC ~0.50 because on 5-19
   gene networks node identity leaks through the labels; it was replaced by the leave-family-out protocol.)

5.8 Scalability case study (SERGIO DS2: 400 genes, 37 TFs; ONE data set, reduced budget: models trained from scratch for
    only 300 optimiser steps, no pretraining, 100 trees for GENIE3) - INCONCLUSIVE
      AUROC: Spearman 0.715 | Pearson 0.684 | Geneformer-mini attention 0.633 | GRNBoost2 0.625 | GENIE3 0.567 |
             scGPT-mini perturbation 0.516 | scGPT-mini attention 0.514 | mutual information 0.504 | random 0.500
      The target-expression-only null predictor reaches 0.735 (the node-level confound of 5.2 again).  scGPT-mini did not
      learn anything in 300 steps on 401-token cells (CPU budget), so this says nothing about how the approach scales.


6. HOW TO RUN THE REAL PRETRAINED MODELS (needs internet + a GPU: notebooks/colab_real_models.ipynb on Colab)
------------------------------------------------------------------------------------------------
   1. python scripts/download_real_data.py --out external
         BEELINE-data.zip + BEELINE-Networks.zip (Zenodo, md5-checked), Geneformer-V1-10M + gc30M dictionaries
         (HuggingFace, selected files only), scGPT whole-human (Google Drive, gdown), MGI mouse/human orthologs
         Sources:  BEELINE data + networks  https://zenodo.org/records/3701939
                   Geneformer               https://huggingface.co/ctheodoris/Geneformer
                   scGPT whole-human        https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y
                   MGI orthologs            https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt
   2. python scripts/run_official_fm.py --beeline-root external/BEELINE --dataset hESC --network ChIP-seq \
         --scgpt-dir external/models/scGPT_human --geneformer-dir external/models/Geneformer/Geneformer-V1-10M \
         --gf-dict-dir external/models/Geneformer/geneformer/gene_dictionaries_30m --random-init-control --device cuda
      (mouse data sets: add --ortholog-map external/HOM_MouseHumanSequence.rpt)
      (all networks of a data set at once: --networks ChIP-seq Non-specific-ChIP-seq STRING --skip-existing; the
       models run once per data set - same genes and cells - and every finished step is cached in
       results_official/cache/, so an interrupted run resumes; the notebook has one cell per data set)
   3. python scripts/run_official_gnn.py --results results_official          (optional, GPU: ~20 min on G4; CPU: days)
         hybrid GNN with the released-model embeddings, leave-one-data-set-out per network type and gene-disjoint
         (3 folds by human symbol), ablations, the untrained-embedding control and the references on the same pairs
         -> results_official/hybrid/<run>_metrics.csv
   4. python scripts/analyze_official.py --results results_official
         REPORT_official.txt (released weights vs untrained copy / GENIE3 / chance, by network and species, ranking,
         hybrid GNN when present), figures/real_*.png and interactive_network_real.html in results_official/analysis/
   On Colab a private repository is cloned with a GitHub token stored as the Colab secret GH_TOKEN (see the
   notebook); while the repository is public a plain clone works and no token is needed.
   What the script does:
     * data: BEELINE's own gene selection (utils/generateExpInputs.py: Bonferroni p < 0.01, significant TFs +
       the 500/1000 most variable non-TF genes) and BEELINE's TF-edge evaluation universe (BLEval/EarlyPrecision.py);
       ExpressionData.csv holds log(TPM/FPKM+1) values, so no second normalisation (log2 assumed, --input-scale)
     * one common gene panel = genes known to scGPT AND Geneformer; classical baselines and the node-level null
       predictors run on the same panel
     * scGPT: attention (target query -> TF key, mean of layers/heads) and value -> 0 knock-out on hidden genes
     * Geneformer: every cell is rank-value encoded over its whole transcriptome (log values converted back to a
       linear scale), read out on the panel; V2 dictionaries (<cls>/<eos>) are detected; deletion shifts are
       null-corrected for the position artefact (control deletion of the neighbouring token, section 5.2)
     * --random-init-control: the same read-outs on randomly initialised copies of both models
     * outputs: metrics CSV, score matrices + gene embeddings (results/scores format, for the analysis / hybrid
       GNN), the evaluated panel in BEELINE format, a run log incl. the checkpoint key check
   Caveats: (a) only the 'continuous' value encoder of the released scGPT checkpoints is implemented; (b) scGPT
   cells keep their zero-expression genes as bin 0 (dropping them per cell is not implemented); (c) the log base
   of BEELINE's files is not documented - it only affects Geneformer's encoding.


7. LIMITATIONS
------------------------------------------------------------------------------------------------
   Part A (real data):
   * Reference networks are incomplete and of different kinds; ChIP-seq marks binding, not regulation, and is dense
     for some cell types (mHSC 52-58% of the evaluated pairs), which pushes every AUROC towards 0.5.
   * Only the genes known to both models are evaluated (503-936 genes per data set), not the whole transcriptome.
   * Mouse data are mapped to human symbols (MGI 1:1 orthologs) because both models are human models.
   * One checkpoint per model (scGPT whole-human, Geneformer V1-10M), no fine-tuning; 200 cells per perturbation
     read-out; attention averaged over all layers and heads (fixed a priori).
   * The node-level confound (highly expressed TFs have more reference targets) inflates AUROC on some runs; compare
     with the "TF expression only" null and with within-TF AUROC.
   * Hybrid GNN: leave-one-data-set-out alone is not label-disjoint on the real data (shared networks, 5R.5), hence the
     gene-disjoint protocol; it scores about 1/3 of the pairs (same-fold pairs) and never transfers to unseen networks.
     Its gain over untrained embeddings is clear within TFs but not significant within targets (5R.5).
   * Only 7 independent data sets: the strongest possible paired result is 7/7 (p = 0.016), and small effects cannot be
     resolved.
   Part B (simulated data):
   * The 3 replicates of a network share the network; the tests in results/RESULTS.txt treat the 33 data sets as
     independent.  Over the 11 networks the conclusions hold (scGPT-mini read-outs > chance, p <= 0.005; scGPT-mini
     vs GENIE3 not significant; Geneformer-mini not above chance); only 'pretraining helps perturbation' weakens to
     p = 0.04.
   * Mini models, simulated data (section 0, part B).  Real cells have thousands of genes, real pretraining corpora are
     ~10^7 cells, and real references (ChIP-seq, STRING) are noisy and incomplete; simulated data have a clean,
     complete ground truth and a very small gene panel (5-19 genes; 100 for SERGIO).  With so few genes a
     directed edge is hard to separate from indirect effects, and per-data-set AUROCs have wide uncertainty
     (hence the pooling over 33 data sets and the bootstrap CIs).
   * The tree-ensemble baselines are re-implementations on scikit-learn (the arboreto package does not run with
     current dask/pandas); GRNBoost2's default max_features=0.1 is a handicap on 7-gene panels, as in BEELINE.
   * Pretraining on replicates of the same networks shares gene tokens (like a real FM that has seen the same
     genes), but the replicates are simulated from the same model - this is optimistic for transfer.
   * Hybrid GNN numbers are from a supervised leave-family-out protocol with only 9-10 training networks per fold.
   * Hyper-parameters of the mini models were only lightly tuned.  A first test run on three benchmark
     data sets (LI, HSC, BF, replicate 0) showed that early stopping on the validation loss stopped training far too
     early; the final fixed optimiser-step budget (1000 steps from scratch) was then chosen on separate development
     data sets (replicate 99).  The benchmark data sets are therefore not completely untouched by this one decision.
   * Only 3 pretraining seeds/folds; fold-to-fold variation is not separately reported.


8. LICENSES / CREDITS
------------------------------------------------------------------------------------------------
   Boolean model files (grnfm/data/boolean_models/) and the idea of the simulation protocol: BoolODE / BEELINE,
   Pratapa et al., Nature Methods 17:147 (2020), GPL-3.0.  SERGIO (data/benchmark/DS1_*, DS2_*): Dibaeinia &
   Sinha, Cell Systems 11:252 (2020), GPL-3.0 - the shipped SERGIO data sets are derived from their published
   clean simulations.  scGPT: Cui et al., Nature Methods (2024).  Geneformer: Theodoris et al., Nature 618:616
   (2023).  GENIE3: Huynh-Thu et al. (2010).  GRNBoost2: Moerman et al. (2019).  The code in grnfm/ was written
   for this project; because it ships GPL-3.0 derived data, treat the package as GPL-3.0 when redistributing.
