================================================================================================
 Reverse Engineering Gene Regulatory Networks from Single-Cell Foundation Models:
 Do scGPT and Geneformer Learn Gene Regulation?
================================================================================================
 (Turkce ozet icin:  PROJE_ANLATIMI_TR.txt      |      plain-language overview:  PROJECT_OVERVIEW_EN.txt)


0. READ THIS FIRST - WHAT IS REAL AND WHAT IS NOT
------------------------------------------------------------------------------------------------
The project was implemented and run in a sandbox WITHOUT access to the sites that host the real
material (zenodo.org, huggingface.co, drive.google.com were blocked).  Consequently:

  * The REAL pretrained scGPT ("whole-human") and Geneformer checkpoints were NOT available.
    All "foundation-model" results in this package come from MINI models that were trained here:
        - "scGPT-mini"      : the scGPT architecture (same layer / parameter names as the official code),
                              trained with scGPT's masked-value-prediction objective
        - "Geneformer-mini" : a HuggingFace BertForMaskedLM (= the Geneformer architecture), trained on
                              Geneformer's rank-value encoding with masked-gene prediction
    They have d_model=64, 2 layers (the originals: 512/12 and 256/6 ... 768/12), and were "pretrained" on ~12k
    simulated cells, not on 30 million real ones.  Therefore the numbers answer the question
        "does the attention / in-silico-perturbation machinery of a transformer trained with these
         objectives recover regulation, and under which conditions?"      (controlled, ground truth known)
    and NOT the question
        "does the released scGPT / Geneformer model contain regulatory knowledge?"
    The second question needs the real weights.  Everything required to ask it is implemented and tested
    with mock checkpoints:  grnfm/models/official.py, scripts/run_official_fm.py, scripts/download_real_data.py
    (section 6).  Please do not quote the mini-model numbers as results for the released models.

  * The REAL BEELINE experimental data sets (hESC, hHep, mDC, mESC, mHSC-*) and their ChIP-seq / STRING
    reference networks (Zenodo) were NOT available either.  The benchmark therefore uses
        - the six BEELINE *synthetic* networks (LI, LL, CY, BF, BFC, TF) and the four BEELINE *curated*
          Boolean models (GSD, HSC, mCAD, VSC), simulated with a re-implementation of the BoolODE protocol
          (the model files are the ones published by the BEELINE authors; my GSD reference network equals
          BEELINE's published one: 79/79 edges, 79/79 signs),
        - SERGIO's published 100-gene data set (DS1) with technical noise (library size, outliers, dropout,
          UMI sampling) added, and the 400-gene DS2 as an optional scalability case study.
    A loader for the real BEELINE archive exists (grnfm.data.datasets.load_beeline_real) but was not run
    against real data.

  * Nothing in this package fabricates or edits results: every table / figure in results/ is produced by
    "python run_all.py" from the code in this folder.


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

Controls that make the claims interpretable (this is the heart of the design):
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
   grn/embeddings.py           gene embeddings from the models (hybrid node features)
   hybrid/gnn.py               hybrid GNN (dense GCN, residual edge decoder, leave-family-out)  [Bilge]
   analysis/stats.py           Friedman / Nemenyi / Wilcoxon-Holm / bootstrap                  [Bilge]
   analysis/interpret.py       error taxonomy, motif recall, hubs, mutual-inhibition switches  [Bilge]
   analysis/interactive.py     self-contained interactive network explorer (HTML)              [Bilge]
   analysis/figures.py, report.py   figures and the plain-text results report
   pipeline.py                 orchestration (multiprocessing)
 scripts/run_official_fm.py    run REAL scGPT / Geneformer checkpoints on any data set
 scripts/download_real_data.py fetches real BEELINE data + weights + orthologs (needs internet; .sh = wrapper)
 scripts/analyze_official.py   tables, tests, figures and network explorer from the real-model runs
 notebooks/colab_real_models.ipynb   runs the released models on all real data sets on a Colab GPU
 tests/                        33 unit / integration tests (pytest)
 data/benchmark/               every data set used (BEELINE format: ExpressionData.csv, refNetwork.csv, TFs.csv, ...)
 results/                      RESULTS.txt (all tables+statistics), figures/*.png, *.csv, interactive_network.html


3. INSTALL AND RUN
------------------------------------------------------------------------------------------------
   python -m venv venv && source venv/bin/activate
   pip install -r requirements.txt                 # CPU-only torch is enough
   python -m pytest -q tests                       # ~2-5 min, 33 tests
   python run_all.py --quick                       # smoke test, a few minutes, writes to /tmp/grn_quick
   python run_all.py                               # full benchmark (about 1.5-2 h on 4 CPU cores)
   python run_all.py --stage analysis              # rebuild tables/figures/report from saved results
   python run_all.py --stage large rescore analysis   # optional 400-gene scalability case study (~30 min, 1 core)
Open results/interactive_network.html in a browser for the interactive network explorer.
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


5. RESULTS (generated by this code; copy of the key numbers - the full tables are in results/RESULTS.txt)
------------------------------------------------------------------------------------------------
All numbers: 33 data sets (30 BoolODE simulations + 3 SERGIO DS1 replicates), mean over data sets, 95% bootstrap CI
over data sets in results/RESULTS.txt.  "mini" = the small models trained here (section 0).  Pretrained = pretrained on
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
     uncorrected), not attention (+0.017, p = 0.65).  Fine-tuning adds nothing significant.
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
   attention target-query -> TF-key, mean of layers and heads (pre-registered primary) 0.684 | last layer only 0.626 |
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
   2. python scripts/run_official_fm.py --beeline-root external/BEELINE --dataset hESC --network ChIP-seq \
         --scgpt-dir external/models/scGPT_human --geneformer-dir external/models/Geneformer/Geneformer-V1-10M \
         --gf-dict-dir external/models/Geneformer/geneformer/gene_dictionaries_30m --random-init-control --device cuda
      (mouse data sets: add --ortholog-map external/HOM_MouseHumanSequence.rpt)
      (all networks of a data set at once: --networks ChIP-seq Non-specific-ChIP-seq STRING --skip-existing; the
       models run once per data set - same genes and cells - and every finished step is cached in
       results_official/cache/, so an interrupted run resumes; the notebook has one cell per data set)
   3. python scripts/analyze_official.py --results results_official
         REPORT_official.txt (released weights vs untrained copy / GENIE3 / chance, by network and species, ranking),
         figures/real_*.png and interactive_network_real.html in results_official/analysis/
   On Colab the private repository is cloned with a GitHub token stored as the Colab secret GH_TOKEN (see the notebook).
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


7. LIMITATIONS (please read before quoting numbers)
------------------------------------------------------------------------------------------------
   * Mini models, simulated data (section 0).  Real cells have thousands of genes, real pretraining corpora are
     ~10^7 cells, and real references (ChIP-seq, STRING) are noisy and incomplete; simulated data have a clean,
     complete ground truth and a very small gene panel (5-19 genes; 100 for SERGIO).  With so few genes a
     directed edge is hard to separate from indirect effects, and per-data-set AUROCs have wide uncertainty
     (hence the pooling over 33 data sets and the bootstrap CIs).
   * The tree-ensemble baselines are re-implementations on scikit-learn (the arboreto package does not run with
     current dask/pandas); GRNBoost2's default max_features=0.1 is a handicap on 7-gene panels, as in BEELINE.
   * Pretraining on replicates of the same networks shares gene tokens (like a real FM that has seen the same
     genes), but the replicates are simulated from the same model - this is optimistic for transfer.
   * Hybrid GNN numbers are from a supervised leave-family-out protocol with only 9-10 training networks per fold.
   * Hyper-parameters of the mini models were only lightly tuned.  Disclosure: a first smoke test on three benchmark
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
