# InlayFake: A Benchmark for Mixed-Origin Object Understanding in Real Photographs

> **Status box (kept current by agents; delete before submission)**
>
> | Item | State |
> |---|---|
> | Last updated | 2026-12-01 (audit done, no deadline; work paused 27 Oct to 27 Nov) |
> | Open Images held-out domain (Table 5b, §4, §7.5) | 2026-12-01 (run task4_openimages: insert, detect, forensics, compose; evaluate_ood 2026-11-30T16:17:06Z UTC, CPU): Table 5b and finding drafted; 97 photographs, 77 verified AI objects, six classes. Methods transfer (L3 AUROC 0.89–0.90 vs 0.97 on COCO, overlapping intervals), val-fitted thresholds do not (L3 false accusation 16.5% vs 5.0%). Cause of the JPEG-bag rise untested |
> | Robustness, post-processing (Table 5a, §7.5) | 2026-11-27 (run task4_robustness: postproc, detect, forensics, compose; evaluate_robustness 22:40Z UTC, clean side run task3_detection_natural): L3 AUROC 0.976 → 0.89–0.96, TruFor 0.907 → 0.61–0.81; thresholds fitted on clean val break (L3 TPR at 5% FPR 0.93 → 0.51 at JPEG 50; composed systems call 2–27% of found AI objects AI at JPEG 50); Figure 3 drawn; Open Images in Table 5b (next row) |
> | Composed systems (Table 4) | 2026-11-27 (run task3_detection_natural, compose + evaluate_compose 18:08Z UTC): joint AP 0.47–0.55 vs 0.31 without origin information; photographed objects called AI 0.0–0.3%, pasted objects 12–32%; abstention at ≤ 1% risk keeps 97–98% and withholds AI claims; §7.5 robustness and Open Images (Tables 5a, 5b) done |
> | L3 crop classifier | 2026-11-26/27 (run task3_detection_natural, stages cropcls + evaluate_origin, CPU, from the saved CLIP features): Table 3 rows added (AUROC 0.976 vs real objects; 0.782 vs C3 pastes, 0.881 when pastes are training negatives); C2 sham-box rate 66.7% [56.7, 76.7] (2026-12-01); H4 in Tables 5a, 5b |
> | H3 and H5 (Stage 2 baseline) | 2026-10-26 (evaluate_origin 09:15Z UTC): §7.4 Table 3 + finding (TruFor region-pooled AUROC 0.907, but 0.532 vs C3 pastes, flags 44% of C2 sham boxes: detects editing, not AI origin), §7.6 forensic and detector controls, §7.7 Table 6 + finding (VLMs: no false-AI claims, 1/90 AI objects called AI), Abstract H3 and H5-baseline clauses. Origin-aware prompt run (2026-12-01): Qwen2.5-VL with evidence calls 3.3% of AI objects AI (grounded 1.1%), the evidence alone 50.0%: negative for H5, the VLM ignores the evidence; false detections in C2 boxes [[TBD]] |
> | Learned forensics | 2026-10-26: TruFor (L1, authors' code and weights) and UnivFD (L2, CLIP ViT-L/14 + authors' probe; object crops 1.3× resized to 224, a stated deviation from UnivFD's crop-only protocol) implemented and CPU-tested; 2026-10-26 run on all 2,315 images (TruFor 4:16, UnivFD 2:38; weights MD5-checked); origin metrics (H3) not computed yet [[TBD]]. §5 text unchanged (already describes them) |
> | Task 3 detection | 2026-10-23 (run task3_detection_natural, frozen ledger data/inlayfake_v4, 2,315 images): 4 detectors and 5 hand-crafted forensic methods complete on C0–C4; detector time ≈ 47 min (Grounding DINO 41:45), forensics 5:05. 2026-10-25: H1/H2 evaluated (§7.2 Tables 2c/2d, §7.3 Table 2e; Abstract H1/H2 sentences filled; §6 strata defined). H1: confidence AUROC 0.41–0.45 vs same-class photographed, 0.51–0.57 vs C3 paste. H2: C4 − C2 flip excess on uncovered objects +0.5/+1.0 pp (RT-DETR/Grounding DINO), n.s. for CNNs. Figure 2 (H2 by distance, 2026-10-25: Grounding DINO excess over C2 persists at 1–4 box lengths; Faster R-CNN changes nothing beyond half a box length); TruFor/UnivFD and Stage 2 prompts not yet run |
> | Natural placement in §4 | 2026-10-21: rewritten for the benchmark version: Qwen3-VL-8B box mode with one merged placement question (Box 1, full prompt), three checks only (15 px / 0.1% measured; elongation ≤ 3× the class's; ≤ 30% of any labelled object or person), one re-ask with the failures, next class, no fallback; no review gate (author), hand audit of every C4 afterwards; self-judge AUROC 0.44/0.50 (dropped). Table 1c replaced by the benchmark's rules. Pilot 44 of 50 (run task2_pilot_natural_qwen_free). Full run configs/insertion_natural_box.yaml not started [[TBD]]. Box 1 (~250 words) may move to the supplementary for the page limit. Earlier Molmo and rule-based versions are in docs/RESEARCH_LOG.md |
> | Full natural run done | 2026-10-23 (run task2_insertion_natural_box): 427 of 544 photos with a verified AI object (boxes 1/2/3: 350/57/20), 425 complete C0–C4, 76 classes; author review of C2/C3/C4 done (reported 2026-11-27; number of rejected edits [[TBD]]) |
> | Natural-placement pilot v3 | 2026-10-20 (run task2_pilot_natural_v3): more spots/classes per photo: 19 of 50 photos (v2 18), same quality (paper/results/task2_pilot_natural_four_way.json) |
> | Natural-placement pilot v2 | 2026-10-20 (run task2_pilot_natural_v2): with surface rule, larger boxes and box-fill rule: 18 of 50 photos with a verified AI edit, 72% on a fitting surface (random 46%), objects median 1.8% of the image (random 0.8%) (paper/results/task2_pilot_natural_three_way.json; pilot, not yet a paper result) |
> | Natural-placement pilot | 2026-10-19 (run task2_pilot_natural, 50 photos): VLM-pointed, depth-scaled boxes; 33/50 photos get a natural spot; VLM realism check unusable (off); 28 of 50 photos with a verified natural AI edit; vs random placement on the same photos: on a fitting surface 64% vs 46%, objects smaller (median 0.5% vs 0.8% of the image) (paper/results/task2_pilot_natural_vs_random.json; pilot, not yet a paper result). If adopted, §4 placement text and a new full run follow |
> | Insertion run done | 2026-10-18 15:02: all 544 photos complete C0–C4 (AI edits: 464 free-space, 38 occluding, 42 anywhere; the bed and train close-ups pass only in the bottom-left corner at threshold scores, flagged), 1,088 edited images (paper/results/task2_insertion_final.json). Human audit (all 544 C4 edits; C2 not audited) and Table 1 counts pending |
> | Merged run | 2026-10-18: 537 of 544 photos with a verified AI edit (464 free-space, 38 occluding, 35 anywhere), 7 dropped and re-run with 6 more boxes off the real same-class object (paper/results/task2_insertion_merged_round_final.json) |
> | Scope change 2 | 2026-10-18 (author): the two AI placement rules (free space, occlusion) merged into one condition C4 (a class already in the photo, placed anywhere; verified free-space edit kept, else verified occluding edit, else new box anywhere; C2/C3 at the chosen box). 44 photos had no AI object under the separate rules. §4 conditions, rationale, Tables 1/1b, verification text, §6 and H2 analysis plan rewritten; H2 loses its controlled occlusion condition (covered objects analysed observationally). Merged run in progress |
> | Scope change | 2026-10-17 (author): SDXL is the only generator; SD2 and the held-out FLUX/Kandinsky generator are dropped for time. H4 keeps post-processing + Open Images; held-out-generator results (old Table 5 grid) removed; Abstract, §1, §4, §5, §7.5, §8 reworded |
> | Drafted | Abstract (skeleton), §1 Intro, §2 Related work, §3 Task, §4 Benchmark construction (design), §5 Methods evaluated, §6 Metrics, §8 Limitations/Ethics |
> | Waiting on results | Abstract H3–H5 sentences and §7.4–7.7; Figures 1, 3–5; Tables 3–6 |
> | Experiments done | Task 1 complete (run task1_real_baseline, final evaluate 2026-10-11): 4 detectors and 5 hand-crafted methods on 544 × (C0, C1) real photos; §7.1 Tables 2a/2b final with 200-resample bootstrap CIs; label audit applied (77 add / 26 ignore / 4 reject, Table 2a uses audited labels), re-checked and confirmed by the author. Task 2: insertion + verification code complete and CPU-tested (branch week-2-ai-insertion). SDXL pilot (run task2_pilot, 2026-10-16, 46 planned sources, attempt 1 only): verifier-confirmed insertion 4/46 C4 and 1/38 C4-occ, sham 46/46 pass, 21.6 s per SDXL image (paper/results/task2_pilot_round1_*.json). Insertion design must change before the full run; §4 success-rate TBD left open on purpose because the pilot settings will not be the final ones. Second pilot with surface placement (run task2_pilot_surface): C4 0/35, C4-occ 4/19, so placement is not the cause; a 12-job diagnostic shows the edit-window size is (window 2.5× / 1.5× / 1.2× → 1 / 5 / 7 of 12 verified; paper/results/task2_window_scale_diagnostic.txt). Window size awaits the author's decision. Design change (author, 2026-10-16): the inserted class is now one already in the photo's audited GT (any class except person) instead of ten fixed categories; §4 rewritten; pilot re-planned (run task2_pilot_inphoto: 41/50 plans, 34 with C4-occ, 31 classes). Same-class pilot generated at window 1.2× with the looser verifier (IoU ≥ 0.3 or ≥ 80% inside the box): C4 27/41, C4-occ 17/34 verified after ≤ 3 attempts, C2 41/41 (paper/results/task2_pilot_inphoto_final_verify.json); §4 verification text updated. With re-plan on failure (up to 3 new boxes): C4 38/41, C4-occ 25/34 verified, C2 39/41 (paper/results/task2_pilot_inphoto_replan_verify.json). With class switch and C4-occ-only plans (2026-10-17): C4 39/41, C4-occ 35/41; 46 of 50 photos have a verified AI object (paper/results/task2_pilot_inphoto_classswitch_verify.json). With C4-occ boxes sized from the covered object: C4-occ 37/42, 48 of 50 photos (paper/results/task2_pilot_inphoto_targetsize_verify.json). With a class not in the photo as last resort: 49 of 50 photos, one such edit (paper/results/task2_pilot_inphoto_outside_verify.json). With a C4-occ box anywhere as very last resort: 50 of 50 photos (one doubtful tiny object; paper/results/task2_pilot_inphoto_anywhere_verify.json). Full run task2_insertion planned on the 544 week-1 photos (544 of 544, configs/insertion_inphoto.yaml), generation pending; success rate stays TBD until it finishes |
> | Approx. length | ~3,800 words of text (CVPR limit ≈ 8 pages ≈ 6,000–6,500 words with figures); §4 condition rationale added 2026-10-17 (~450 words, may need shortening for the page limit) |
> | Design decision | 2026-10-18: §4 explains how C3 is built and why C0, C3 and C4 alone would not suffice (C1 matched-encoding reference, C2 separates AI objects from AI-repainted pixels; ~370 words added). 2026-10-17 (author): C2 sham edit kept as a control; its justification and scoring (never an AI object; separate edited-background flag rate) written into §4, §6, §7.6 |
> | To verify | every reference marked [verify]; CVPR 2027 dates; dataset licence statement |
>
> Terminology (status box only): C4-occ = the occlusion placement rule of the AI insertion before 18 Oct 2026 (cover 20–50% of one real object); since then it is part of the single AI condition C4.
>
> Conventions: `[[TBD: ...]]` = result not yet available. Every number carries
> `<!-- run:<run_id> -->`. Nothing in this draft is a measured result unless it is tagged.

---

## Abstract

Generative editors can insert photorealistic objects into real photographs. The result is a
*mixed-origin* scene in which photographed and AI-generated objects coexist. Object detectors
correctly recognise such inserted objects, since they are visible, but they do not say where an
object came from. Meanwhile, image forensics operates at the level of whole images or pixel masks, not
semantic instances. We introduce **InlayFake**, a benchmark for *mixed-origin object understanding*:
localising and recognising every object in an edited photograph and estimating, with calibrated
uncertainty, whether each one was photographed or AI-inserted. InlayFake builds
[[TBD: N]] edited images from 544 COCO photographs under five matched conditions (original,
resave, sham edit, real-object paste, AI insertion of a class already in the photograph) using the SDXL inpainting
model, plus a source-domain-held-out test set from Open Images. Every instance carries a provenance record. We evaluate four detector
families and [[TBD: 9]] hand-crafted and learned forensic methods at the instance level. We find that
detector confidence separates AI-inserted from photographed objects only weakly (AUROC 0.41–0.45 against same-class photographed objects; AI objects score *lower*, but higher than real objects pasted into the same box) <!-- run:task3_detection_natural, evaluate 2026-10-25T12:08:39Z, file:paper/results/task3_evaluate_summary.md -->,
that insertions change predictions on untouched real objects only slightly beyond the sham edit (at most +1.0 percentage point of detected/missed flips, significant for the two transformer detectors only, and no larger than re-encoding the photograph) <!-- run:task3_detection_natural, evaluate 2026-10-25T12:08:39Z, file:paper/results/task3_evaluate_summary.md -->,
that per-object forensic scoring separates AI-inserted from untouched photographed objects far better than image-level scoring (TruFor AUROC 0.907 vs 0.636) but cannot tell them from real objects composited into the same place (AUROC 0.53), so it detects editing rather than AI origin <!-- run:task3_detection_natural, evaluate_origin 2026-10-26T09:15:39Z, file:paper/results/task3_h3_origin.csv --> [[TBD: H4 finding incl. post-processing and held-out domain]],
and that VLMs asked about origin almost never call an AI object AI (1 of 90) while making no false accusations <!-- run:task3_detection_natural, evaluate_origin 2026-10-26T09:15:39Z, file:paper/results/task3_vlm_objects.csv, task3_vlm_images.csv --> [[TBD: H5 finding with origin-aware prompts: does / does not reduce false origin claims]].
We release the benchmark protocol, provenance ledger and baselines.

---

## 1. Introduction

Text-guided inpainting [Rombach et al. 2022; Podell et al. 2024; BFL 2024] lets anyone add a
plausible chair, cup or dog to a real photograph in seconds. Most such edits are benign. They are
creative, decorative or commercial. Still, they raise a question that existing vision systems do not
answer: **which objects in this photo were actually there?**

Two lines of work come close but answer different questions. *Object detectors* [Ren et al. 2015;
Zhao et al. 2024; Liu et al. 2024] are trained to report what is visible, and an inserted chair *is*
visible. Labelling it "chair" is semantically correct, not a failure. *Image forensics* decides
whether a whole image is synthetic [Wang et al. 2020; Ojha et al. 2023; Guillaro et al. 2025] or
localises manipulated pixels [Guillaro et al. 2023; Qu et al. 2024; Wang et al. 2025]. Recent
multimodal systems also explain these decisions in language [Xu et al. 2025; Huang et al. 2025].
However, a manipulation mask is not an object: editors alter background pixels, shadows and
neighbouring objects, and a mask says nothing about which *instance* is synthetic. The
capability that is missing is **object-origin estimation**: a per-instance, calibrated decision
of *photographed* vs *AI-inserted*, with the option to abstain.

Measuring this capability is subtle. A naive benchmark that inserts AI objects and compares them
against untouched photos confounds origin with many nuisances. Generators re-encode images, change
resolution, leave compositing seams and modify pixels outside the requested region. Any of these can
be exploited as a shortcut [Guillaro et al. 2025]. Moreover, standard detection labels are themselves
incomplete [Incomplete Benchmarks 2026], so an unlabelled real object can be mistaken for an
insertion-induced false positive.

InlayFake addresses these issues with **matched controls**. For every source photograph, we generate
an identical-encoding resave, a *sham* edit (same mask and generator, no object), a *real-object paste*
(a photographed object composited into the same box) and an AI insertion of a class already in the
photograph, which may or may not cover original objects. All of these share one box. Contrasting the conditions separates the
effect of AI origin from encoding, editing and compositing. A per-instance **provenance ledger**
records intended and actual edit masks, so ground truth is auditable.

**Contributions.**
1. We formalise *mixed-origin object understanding*, a per-instance origin task with calibrated
   abstention, and separate it from semantic detection (§3).
2. We build **InlayFake**, a benchmark with six matched conditions, verified AI insertions from an
   open inpainting model (SDXL), audited labels and a provenance ledger (§4).
3. We run an instance-level study of four detector families and of hand-crafted and learned forensic
   methods, scored image-level, region-pooled and instance-conditioned, alone and composed with
   detectors (§5–§7).
4. We measure the origin claims that vision-language models make when describing mixed-origin
   images, with and without grounded origin evidence (§7.7).
5. We report [[TBD: key findings, 1–2 sentences each, after experiments]].

---

## 2. Related work

**Object detection and its evaluation.** Two-stage [Ren et al. 2015], one-stage [Redmon et al. 2016;
Jocher & Qiu 2024], transformer-based [Carion et al. 2020; Zhang et al. 2023; Zhao et al. 2024] and
open-vocabulary detectors [Liu et al. 2024; Minderer et al. 2023] are evaluated on COCO [Lin et al.
2014] by semantic correctness alone. Recent re-annotation of COCO, VOC, Cityscapes and KITTI shows that
missing labels and annotation ambiguity change conclusions [Incomplete Benchmarks 2026]. We follow
that lesson by auditing the labels of our source photographs. Metamorphic testing inserts objects to
probe detector robustness [Wang & Su 2020], and synthetic object compositions are used to *train*
detectors [SOC 2026]. We instead ask whether inserted objects can be *identified as inserted*, and
whether they disturb recognition of the real objects around them.

**AI-generated image detection.** Detectors of fully synthetic images exploit generator fingerprints
and frequency artefacts [Wang et al. 2020; Durall et al. 2020; Corvi et al. 2023] or foundation-model
features [Ojha et al. 2023]. Benchmarks such as GenImage [Zhu et al. 2023] test generalisation across
generators. B-Free [Guillaro et al. 2025] shows that such detectors learn format and content shortcuts
and controls them with matched training data. Our encoding policy and sham/paste conditions apply the
same principle to evaluation.

**Manipulation localisation.** Classical forensics detects local inconsistencies in compression and
noise: error level analysis [Krawetz 2007], JPEG ghosts [Farid 2009], blocking-artifact grids [Li et
al. 2009], noise-level inconsistencies [Mahdian & Saic 2009] and rich residual models [Fridrich &
Kodovsky 2012; Cozzolino et al. 2015]. Learned localisers include ManTra-Net [Wu et al. 2019], CAT-Net
[Kwon et al. 2022] and TruFor [Guillaro et al. 2023]. MIML [Qu et al. 2024] scales manipulation
annotation. OpenSDI [Wang et al. 2025] and BR-Gen [BR-Gen 2026] localise *diffusion-generated* regions.
These methods output pixel masks. We link their evidence to semantic instances, and we evaluate the
false-accusation rate on intact photographed objects.

**AI object edits in COCO photographs.** Several recent datasets inpaint objects into COCO
images: CocoGlide [Guillaro et al. 2023], TGIF [TGIF 2024], COCO-Inpaint [COCO-Inpaint 2025] and
COinCO [COinCO 2026]. COinCO, the closest to our setting, replaces one object per image and uses an
object detector to keep only edits where the new object appears. TGIF releases each edit both
spliced into the original and fully regenerated. INP-X [INP-X 2026] shows that whole-image detectors
largely key on the global artefacts of the generator's autoencoder, which is the confound our
resave, sham-edit and mask-only composite controls are designed to remove. These works label the
edited region or the edited object. We additionally label the origin of every object, include a
real-object paste control and a same-class real counterpart in the same photograph, and measure
how frozen detectors and forensic methods treat inserted and photographed objects side by side.

**Explainable forensics and captioning.** FakeShield [Xu et al. 2025] and SIDA [Huang et al. 2025] pair
localisation with language explanations. Captioning benchmarks measure object hallucination [Rohrbach
et al. 2018; Li et al. 2023], but a caption mentioning an inserted chair is not hallucinating. Our
study evaluates *origin claims* in grounded captions from Florence-2 [Xiao et al. 2024] and
Qwen2.5-VL [Bai et al. 2025].

---

## 3. Task: mixed-origin object understanding

An edited image $I$ contains instances $\{o_i\}$, each with a class $c_i$, a visible extent $b_i$
(box and mask) and an origin $y_i \in \{\text{photographed}, \text{AI-inserted}\}$. We also annotate
two non-binary states: *real-pasted* (photographed, but from another scene) and *mixed/modified*
(an original object altered by the editor). We report them separately. A system receives **only the
final pixels** of $I$. It outputs a set of predictions
$\{(\hat c_j, \hat b_j, s_j, \hat p_j, \hat d_j)\}$, where $s_j$ is a detection score, $\hat p_j$ the
probability of AI origin and $\hat d_j \in \{\text{photographed}, \text{AI}, \text{abstain}\}$ a
decision. Abstention is a prediction, never a ground-truth label. Source images, masks, prompts and
generator identities are evaluation metadata only.

We distinguish three error types: (i) **semantic** errors (missed or misclassified objects,
regardless of origin); (ii) **false accusations**, where a photographed object is labelled AI; and
(iii) **missed insertions**, where an AI object is labelled photographed. Error (ii) is a first-class
harm metric.

---

## 4. The InlayFake benchmark

**Sources.** All photographs come from COCO val2017 [Lin et al. 2014] (5,000 images, 80 object
categories). We use val2017 rather than train2017 because the COCO-trained detectors we evaluate
were trained on train2017, so val2017 photographs are unseen by them. Selection proceeds in four
deterministic steps:

1. *Eligibility.* A photograph is eligible if its shorter side is at least 256 px (excludes 42),
   it has at least one non-crowd labelled object (excludes a further 47), and people cover at most
   30% of its area (excludes a further 490; edits should not centre on people, §8). This leaves
   4,421 eligible photographs <!-- computed 2026-10-17 from the COCO val2017 annotations with the sampling settings of configs/default.yaml (min_image_side 256, max_person_area_frac 0.30), filters applied in this order -->.
2. *Random sample.* The eligible image ids are sorted, shuffled with a random generator seeded
   with the project seed, and the first 600 are taken. The same seed reproduces the same 600.
3. *Splits.* Each photograph is assigned to train / val / test (60/20/20) by hashing its id, so
   all conditions of a photograph share a split and the assignment does not depend on sampling
   order: 362 / 114 / 124 photographs <!-- run:task2_insertion (sample; identical to task1_real_baseline), data/inlayfake_v2/sources.jsonl -->.
4. *Planning* (below) keeps the photographs that admit an insertion plan.

We audit the original labels with a detector ensemble and manual review. Confirmed missing
objects are added and unresolved regions are ignored.
Of 107 candidates in 70 of 544 photographs, we add 77 labels, keep 26 as ignore regions and reject 4 as detector errors <!-- run:task1_real_baseline, file:paper/results/task1_audit_decisions.csv -->.

**Insertion plan.** The real-only baseline (§7.1) fixed the photograph set with a first plan:
for each photograph, one of ten fixed categories (chair, cup, bottle, potted plant, vase, clock,
bench, umbrella, backpack, dog), rotated so that each is used about equally, with a box sized
like a typical COCO instance of that category, placed in free space (no overlap with any labelled
object, 8 px margin, up to 200 random positions); if no position fits, the next category is
tried. Of the 600 sampled photographs, 544 admitted such a free-space box <!-- run:task1_real_baseline (sample/plan/generate, author's laptop, 2026-10-08) -->. The remaining 56 (9.3%) had no free space and are excluded from every
condition. They are close-ups rather than crowded scenes: they have the same median number of labelled
objects as the kept photographs (4), but their object boxes cover a median 97% of the frame (kept: 32%),
and in 52 of the 56 a single object covers more than half the image <!-- run:task1_real_baseline (plan failed_sources, seed 20261008; COCO val2017 annotations), see docs/RESEARCH_LOG.md 2026-10-11 -->.
The benchmark therefore under-represents close-up, frame-filling shots (§8). Of the 544, 363 also
admitted a controlled-occlusion box <!-- run:task1_real_baseline (sample/plan/generate, author's laptop, 2026-10-08) -->.
These 544 photographs are the benchmark's photograph set: the real-only baseline and the
insertion run use exactly the same photographs, so results on unedited and edited images are
comparable. For each photograph the insertion run adds one object of a class that is
**already present** in that photograph's audited ground truth (any COCO class except *person*),
so every edited photograph contains a photographed and an AI-generated instance of the same
class. Among the classes present, the one used least so far is tried first, which keeps classes
as balanced as the photographs allow. Where the new object goes, and how large it is, is decided
by the natural placement described below; one plan (class and box) is shared by every condition
of a photograph.

**Conditions.** (Table 1) C0 untouched; C1 matched resave; C2 sham edit; C3 real-object paste; C4 AI
insertion of a class already in the photograph, at a place chosen by natural placement. An
earlier rule-based placement of the same photographs is kept as a comparison (see
*Random-placement comparison run* below).

*Why each condition.* The conditions form a ladder in which neighbouring rungs differ in roughly
one factor, so that any change in detector or forensic output can be attributed to one cause.
C0 is the photograph exactly as distributed by COCO. It anchors the benchmark to ordinary,
unedited images (detector accuracy and forensic false alarms on real photographs), and it is
where the label audit is done. It is not used as the reference for edits, because its encoding
differs from that of every edited image. C1 applies only the benchmark's decode–encode pipeline
and is therefore the reference for every contrast (re-encoding alone already shifts every
hand-crafted forensic score, §7.1); C0 versus C1 measures that re-encoding effect. C4 adds an AI-generated
object at a natural place in the scene. Three controls isolate what in C4 is specific to *AI origin*:

- *C2 (sham edit)* runs the same generator on the same box with the same pipeline, but with the
  prompt "empty background" (and the object class as a negative prompt); a verifier confirms that
  no object of the class appeared. The box therefore contains AI-repainted background and **no
  object**. C2 is the analogue of a placebo: it receives the editing procedure without the
  object. Without it, a forensic method that flags the C4 box could be responding to regenerated
  pixels rather than to an AI-made object, and a detector change near the box could be caused by
  repainting alone. C2 boxes are never scored as AI objects (§6); they measure how often methods
  flag edited background, and they provide the "editing without a new object" control for H2.
- *C3 (real paste)* composites a *photographed* object of the same class into the same box with
  the same feathered blending. C3 versus C4 contrasts two objects that are both composited, one
  real and one AI-made, so compositing seams alone cannot explain an origin difference.
  No generator is involved: a donor instance of the same class is drawn (with a fixed seed) from
  another COCO photograph, excluding crowd annotations, instances under 48 px on their shorter
  side and instances touching their image border (likely truncated), and preferring donors whose
  aspect ratio is within 25% of the box. The donor is cut out with its COCO segmentation mask,
  scaled with its aspect ratio kept to fit the box (centred horizontally, bottom-aligned, as if
  standing on the ground), and alpha-blended with the same 3 px feather as the AI edits; every
  pixel outside the pasted mask is the original photograph, and the result is saved with the
  same JPEG settings. C3 therefore contains only camera-recorded pixels, with the usual traces of
  cut-and-paste (resampling, a soft seam, possibly mismatched lighting and noise). Its object is
  a real-object negative: calling it "AI" counts as a false accusation. One difference from C4
  remains, and C2 covers it: the background inside a C3 box is untouched, whereas in C4 it is
  regenerated together with the object.
- *C1* versus C2, C3 and C4 separates re-encoding from editing.

*Why not only C0, C3 and C4?* The task is to decide, per object, whether it is AI-made, so one
might expect the original (C0), a real inserted object (C3) and an AI inserted object (C4) to
suffice. Two confounds rule this out. First, C0 is COCO's original file with its own JPEG
history, whereas C3 and C4 have passed through the benchmark's decode–encode pipeline; a method
could separate C0 from C3/C4 by detecting re-encoding alone, which already shifts every
hand-crafted forensic score (§7.1). C1 is not a resize but the same photograph re-saved with
exactly the settings of every edited image, so it is the real, unedited reference with matched
encoding. Second, in C4 the generator regenerates the whole box, background included, not only
the object, while C3 contains no generated pixels; a method that flags C4 but not C3 may detect
*AI-repainted pixels* rather than an *AI-made object*. C2 applies the same generator to the same
box with no object, so a method that flags C2 boxes as often as C4 boxes detects repainting, not
AI objects. C2 also provides the "editing without a new object" control for H2 and a false-alarm
rate on edited real backgrounds. Neither control changes the headline task: positives are only
the AI objects of C4, negatives are photographed objects (including those pasted in C3), and C2
boxes are never scored as objects (§6). Without C1 and C2, a separation of C3 from C4 objects
could only be claimed as "pasted-real versus AI-inserted", not as evidence that methods respond
to AI origin.

C2, C3 and C4 share **one box** per photograph, so they differ only in what fills it: nothing
(C2), a real object (C3) or an AI object (C4). When the AI insertion fails verification and moves
to the placement model's next box, C2 and C3 are regenerated at that box to keep the triple matched.

*Covered real objects.* A new object may cover up to 30% of a labelled real object or person
(Table 1c), as when one object stands partly in front of another; it never covers more, so every
edit adds an object rather than replacing or hiding one. Whether an AI object covers part of a
real object is therefore not assigned by design. We evaluate H2 on original objects that the AI
object does not cover, and analyse covered objects separately, stratified by their recomputed
visible fraction; that analysis is observational, because which photographs received a covering
edit depends on where the placement model put the box and on which edits the verifier accepted.
Partly covered real objects are where a false "AI" accusation is most likely, so origin metrics
are also reported for covered and uncovered real objects. When the AI object covers part of a
real object, so does the C2 sham at the same box: the sham repaints part of that object, which is
then marked *mixed/modified*.

*Natural placement.* Random free-space boxes produced implausible edits (a skateboard in mid-air,
a bird inside a window pane), so the insertion run lets a vision–language model place each new
object where it makes sense in the scene. For every photograph, the classes already present in
its labels (COCO annotations and audited additions, never *person*) are tried in order, the class
used least often so far first. For the first class, Qwen3-VL-8B [[verify: citation]] receives the
whole photograph and one fixed question (Box 1) that lists every labelled object and person as an
occupied place, names the photograph's own objects of the class, states where the class rests and
how (one of 22 class groups, e.g. "lie on the ground, grass, floor or a bench" for a tennis
racket), asks for the whole object at its normal proportions and a minimum size, and gives an
order of preference: a whole object in free space; a place nearer the camera if it would
otherwise be very small; and only when no free space remains, an object cut off by the image
border or partly behind something. The model returns three boxes, best first. The wording is
identical for every photograph of a class, so placement involves no per-image tuning. Each box
is then checked against three limits only (Table 1c): it must be large enough to generate and
verify, not much thinner than the class usually is, and cover at most 30% of any labelled object
or person, so that every edit adds an object instead of replacing or hiding a real one. If all
three boxes fail, the model is asked once more with the failed boxes and the reasons ("covers 85%
of the existing car"); if that fails too, the next class is tried, and a photograph without a
usable box receives no AI edit (there is no random or forced fallback). The first box is
generated; the next ones are used only if the verifier rejects it. No automatic plausibility
filter is applied after placement: asking the same model whether an object in a drawn box would
look natural did not agree with the first author's judgement on the pilot boxes (AUROC 0.44 and
0.50 for two wordings) <!-- run:task2_pilot_natural_qwen_free, file:paper/results/task2_judge_agreement.json -->,
and a yes/no realism check after generation was dropped for the same reason (§7.6
[[TBD: limitation text]]); instead every C4 edit is audited by hand (see *Verification* below). The VLM origin-claim study (§5, Table 6) uses Qwen2.5-VL-3B; the placement model is a
later, larger model of the same family that only chooses the location, which we disclose, and we
compare that judge on natural and random placements [[TBD: VLM check on natural vs random
placement]]. An earlier version let Molmo-7B-D point at a spot and sized the box from the
photograph's own object and monocular depth; its boxes were often upright for objects that should
lie flat (39 of 73 such plans, e.g. a tennis racket standing in mid-air) and it was replaced
<!-- run:task2_insertion_natural, file:paper/results/task2_insertion_natural_plan_50pct.json; count from data/inlayfake_v3/natural_candidates.jsonl, 2026-10-21 -->.

> **Box 1. Placement question** (one per photograph and class; braces are filled per photograph:
> occupied places and the class's own objects as boxes on a 0–1000 grid, the minimum size of
> 15 px on that grid, *where* and *how* from the class group).
>
> *Look at the whole photo and understand the scene: what is happening, where the surfaces are,
> and how big things are at each distance. These places are already taken by people and objects
> (bbox_2d, 0-1000 grid): {taken}. The photo already shows {existing}. Add one more, new {class}
> so that it looks completely natural and makes sense in this exact scene. It should {how} on
> {where}, rest on a real surface (or be in open sky if it can fly), have a realistic size and
> orientation for its distance, fit what is happening in the photo, and not overlap any taken
> place. Draw each box around the whole new {class} with its normal proportions (not a thin
> strip), at least {min} wide and {min} high on the 0-1000 grid. Choose places in this order of
> preference: (1) a whole {class} in free space; (2) if it would be smaller than that there, a
> place closer to the camera, in the lower part of the photo, where it appears larger; (3) only if
> there is no free space at all, a {class} partly cut off by the edge of the photo or partly behind
> something, with the box covering only its visible part. Give 3 different places, best first, as
> JSON: [{"bbox_2d": [x1, y1, x2, y2], "label": "new {class}"}]. Always give 3 places.*
>
> If all three boxes fail a check, the same question is asked again with: *Your earlier boxes for
> the new {class} cannot be used: {box} {reason}; … Give different boxes that follow these
> instructions.*

**Table 1c.** Placement and verification rules of the benchmark (Qwen3-VL box mode). Every other
judgement of plausibility is left to the model's reading of the scene and to the hand audit.

| Step | Rule | Value |
|---|---|---|
| class | already in the photograph (COCO labels and audited additions), never *person*; least-used class first | next class only if no usable box |
| question | one fixed question per class group (22 groups), Box 1 | three boxes, best first |
| check | minimum box (what the generator and verifier handle; measured, see below) | short side ≥ 15 px and ≥ 0.1% of the image |
| check | not thinner than the class usually is (long/short side, either orientation) | ≤ 3 × the class's median COCO elongation |
| check | share of any labelled object or person the box may cover (insertion, not replacement) | ≤ 30% |
| check | maximum box | 25% of the image |
| re-ask | if all three boxes fail a check: the same question plus the failed boxes and reasons | once per class |
| generate | box 1 first; boxes 2 and 3 only after the verifier rejects the previous one | 3 seeds per box |
| verify | the verifier finds the class at the box: score ≥ 0.2; IoU ≥ 0.3 or ≥ 80% inside; not the photograph's own object of the class (IoU ≥ 0.5 ignored) | yes |
| verify | the object's segmented outline fills at least this share of the box | 25% |
| audit | every C4 edit checked by hand after generation | yes |

On the 50 pilot photographs, this procedure gave a usable box for 44 photographs; 36 were settled
by one question and 37 plans come from the first answer, 7 from the re-ask <!-- run:task2_pilot_natural_qwen_free, run_plan_2026-10-21T091847Z, file:paper/results/task2_pilot_natural_qwen_merged_plan.json -->. The six
photographs without a box are crowded or framed tightly (a vase display, a surfer holding a
board, a ski race, a busy motorcycle street, an airplane seen through a window, a zebra herd).
The minimum box size was set from a test rather than assumed: on 42 boxes the model drew in the
pilot (short sides 10–48 px, 3 seeds each), the share of boxes whose edit passed verification did
not fall with size (4–5 of 6 per band from 10–16 px to 40–48 px), and passing edits down to about
15 px were recognisable by eye <!-- run:task2_pilot_natural_qwen_free, file:paper/results/task2_size_limit_test.json -->
[[TBD: confirm on the full run's verification rates by object size]]. For comparison on the same
photographs, the earlier point-based version placed a verified object in 18 of 50 (72% resting on
ground, a table or water, median 1.8% of the image) and random free-space placement in 50 (46%,
0.8%) <!-- run:task2_pilot_natural_v2, run:task2_pilot_inphoto, file:paper/results/task2_pilot_natural_three_way.json -->.
Photographs without a usable box receive no AI edit, so the AI condition covers a subset of the
photographs (C0 and C1 cover all); in the full run, 518 of the 544 photographs received a box <!-- run:task2_insertion_natural_box, run_plan_2026-10-21T115944Z, file:paper/results/task2_insertion_natural_box_plan.json --> (451 from the first answer, 67 after the re-ask); 427 of the 544 photographs received a verified AI object (350 on the model's first box, 57 on the second, 20 on the third), and 425 have all five conditions <!-- run:task2_insertion_natural_box, run_verify_2026-10-23T070146Z, file:paper/results/task2_insertion_natural_box_final.json -->.

**Table 1b.** What each condition tests.

| Cond. | Changed relative to the previous rung | Comparison | What it tests | Used for |
|---|---|---|---|---|
| C0 | — (original file) | C0 | detectors and forensics on unedited real photographs; label audit | baseline, false alarms on real photos |
| C1 | re-encoding with the benchmark pipeline | C1 vs C0 | effect of re-encoding alone | reference for all edits |
| C2 | AI repainting of the box, no object | C2 vs C1 | effect of AI editing without a new object; false "AI" flags on edited background | H2, H3 (control) |
| C3 | a real object composited into the box | C3 vs C2, C4 | compositing a photographed object; real-object negatives in the same box as C4 | H1, H3 (control) |
| C4 | an AI object of a class in the photo, at a natural place (natural placement, ≤ 30% of any real object covered) | C4 vs C1, C2, C3; covered vs not covered | origin of an AI object; occlusion effects (observational) | H1, H2, H3, H4 |

**Generator.** All insertions use SDXL-Inpainting [Podell et al. 2024]. A second seen generator and
a held-out generator were planned but are left to future work (§8). Inpainting operates on a square
window of 1.2× the planned box at the generator's native resolution (a wider 2.5× window mostly
made the generator fill the box with background in our pilot); verification looks at a 2.5×
region. Only pixels inside the dilated rectangular mask are composited back, with a feather that
vanishes at the mask border, so every pixel outside the intended mask is identical to the matched
resave C1.

**Held-out source domain.** To test whether conclusions transfer beyond COCO, we build a small
test-only set of 97 Open Images V7 [Kuznetsova et al. 2020] photographs with conditions C1–C4,
using the same generator (SDXL). No model, calibrator or threshold is fit
on this set. Because Open Images boxes are exhaustive only for classes verified at image level, we
score only verified classes and ignore the rest. The photographs are drawn, class-balanced, from the validation images that have instance masks for the mapped classes; the validation masks cover bottle, cup (mug, coffee cup), vase, dog, backpack and clock but none of chair, bench, umbrella or potted plant, so the held-out set has six insertable classes instead of the ten of the COCO set (100 photographs after skipping 10 without a usable mask, of which 97 received a planned insertion spot; 152 labelled instances, 21 ignore boxes; 77 photographs have a verified AI object after the insertion rounds). <!-- source: data/openimages build 2026-11-30 (stage openimages); run:task4_openimages, ledger data/inlayfake_oi/ledger.jsonl (C0 97, C1 97, C2/C3/C4 77) --> We use Open Images rather than Objects365 because
the latter is part of Grounding DINO's pretraining data [Liu et al. 2024].

**Encoding policy.** All images in C1–C4 pass through the same decode → edit → JPEG (q=95, 4:4:4)
pipeline, so file format cannot reveal origin.

**Verification and annotation.** An open-vocabulary verifier (OWLv2 [Minderer et al. 2023]), which is
not among the evaluated detectors, confirms each insertion: it must find the target class around the edit with score ≥ 0.2 and
either IoU ≥ 0.3 to the planned box or at least 80% of the detection inside it (inserted objects
are often smaller than the box); a detection that coincides with a same-class original object
does not count, and the object's segmented outline must fill at least a quarter of the box. A sham
edit (C2) passes only if the verifier finds no such object; a detection lying for at least a
quarter of its area on a real object of the class is attributed to that object, not to the sham.
A failed edit is regenerated with a new seed, up to three attempts per box; then the next of the
model's boxes for the photograph is used (the sham and paste controls move with it). A photograph
whose boxes all fail receives no AI edit; there is no fallback to random boxes, other classes or
placement anywhere. In the natural run, 427 of the 518 photographs with a box received a verified AI object, 286 on the first seed of their box; the inserted objects cover a median 0.82% of the image <!-- run:task2_insertion_natural_box, run_verify_2026-10-23T070146Z, file:paper/results/task2_insertion_natural_box_final.json --> [[TBD: verification rate by object size]]. SAM [Kirillov et al. 2023], prompted with the
verifier's box and clipped to the edit mask, provides the inserted object's mask and box. Original
objects covered by an insertion keep their visible mask and visible fraction; below 10% visible they
become ignore regions. We record the actual changed region separately from the intended mask, and
we mark original objects overlapped by more than 10% as *mixed/modified*. A person audits
every AI insertion, judging object presence, realism, placement and changes outside the box; a
random subset gives an unbiased estimate of the verifier's error rate [[TBD: audit results]].
Insertions the auditor rejects are removed from the benchmark. Sham edits are checked by the
verifier only.

*Random-placement comparison run.* Before natural placement, the same 544 photographs were edited
with boxes placed by rules alone (free space or occluding a real object, then anywhere). With
re-planning, every photograph received a verified AI object: 464 from the free-space rule, 38 from
the occlusion rule and 42 placed anywhere; close-ups of a single bed and a single train passed only
with boxes in the image corner, at verifier scores at the threshold
<!-- run:task2_insertion (final verify 2026-10-18 15:02), file:paper/results/task2_insertion_final.json -->.
Many of these edits were implausible (objects in mid-air or inside windows), which motivated the
natural placement above; the run is kept to compare detection and forensics on natural and random
placements [[TBD: decide whether it is reported as a separate condition]].

**Table 1.** Conditions and statistics of the benchmark (natural-placement run). Images and
labelled object instances per condition, by origin; *mixed/modified* are photographed objects the
edit partly repainted (more than 10% of their area changed). The 518 photographs are those with a
planned box; the real-only baseline (§7.1) uses all 544. Splits (train / val / test) follow the
photograph. <!-- run:task2_insertion_natural_box, run_verify_2026-10-23T070146Z, file:paper/results/task2_benchmark_table1.csv -->

| Cond. | Description | #images (train / val / test) | #photographed | #mixed/modified | #AI-inserted | #real-pasted |
|---|---|---|---|---|---|---|
| C0 | untouched | 518 (305 / 104 / 109) | 3,778 | – | – | – |
| C1 | matched resave | 518 (305 / 104 / 109) | 3,778 | – | – | – |
| C2 | sham edit | 425 (247 / 88 / 90) | 2,838 | 104 | – | – |
| C3 | real paste | 427 (249 / 88 / 90) | 2,945 | – | – | 427 |
| C4 | AI insert | 427 (249 / 88 / 90) | 2,860 | 85 | 427 | – |

All five conditions exist for 425 photographs (247 / 88 / 90); matched comparisons across
conditions use these. C3 objects are pasted over the scene without updating the labels of real
objects they cover [[TBD: annotate occlusion by pasted objects, or state as a limitation]].

**Figure 1.** [[TBD: example source with C1–C4 panels and instance origin overlays]]

---

## 5. Methods evaluated

**Detectors (frozen, COCO-trained).** Faster R-CNN R50-FPN v2 [Ren et al. 2015], YOLO11-m [Jocher &
Qiu 2024], RT-DETR-R50 [Zhao et al. 2024], and Grounding DINO-T [Liu et al. 2024]. Grounding DINO
receives the same text for every image: the 80 COCO class names, sorted alphabetically and split into
four prompts of 20 names (e.g. "airplane. apple. backpack. …"), one forward pass per prompt because of
its text-length limit. A box's score for a class is the maximum token score over that class name's
tokens; boxes are kept at score ≥ 0.05, and the top 100 per image over all four prompts are evaluated.
The prompt never depends on the image or its edits.

**Hand-crafted forensics.** Each produces a dense map in which higher means more suspicious. For
F3–F5 the map is the absolute deviation of a local statistic from the image median. F1 error level
analysis [Krawetz 2007]; F2 SRM high-pass residual variance
[Fridrich & Kodovsky 2012]; F3 local noise-level inconsistency (wavelet MAD) [Mahdian & Saic 2009];
F4 high-frequency spectral energy [Durall et al. 2020]; F5 JPEG blocking-artifact grid [Li et al.
2009].

**Learned forensics.** L1 TruFor [Guillaro et al. 2023]; L2 a UnivFD-style CLIP probe [Ojha et al.
2023]; L3 a CLIP-feature logistic probe trained on SDXL object crops of our train split (an in-domain
upper reference); L4 B-Free [Guillaro et al. 2025] [[TBD: if runnable]].

**Instance scoring.** Each map-producing method is converted to a per-instance score in three ways:
*image-level* (one score per image), *region-pooled* (mean / 95th percentile inside the instance mask)
and *instance-conditioned* (interior minus a surrounding context ring). Scores are calibrated on val.

**Composed system.** Detector predictions are paired with an origin scorer evaluated on the
*predicted* region. Two thresholds chosen on val define an abstention band.

---

## 6. Metrics

*Semantic*: COCO AP/AR [Lin et al. 2014]. Following COCO, "AP" denotes average precision averaged
over the 80 categories and over IoU thresholds 0.50:0.05:0.95 (i.e. COCO mAP); AP50 uses IoU 0.50 only.
It is reported separately for original and inserted subsets.
*Matched-instance change*: for each original instance, the detected→missed rate, class flips, box IoU
drift and score change from C1 to each condition, stratified by the photograph's edit footprint
(the planned box plus the 6-px mask dilation and one 8-px JPEG block, i.e. every pixel an edit can
change): *covered* (the object's box overlaps the footprint), *uncovered near* (gap smaller than the
footprint's longer side), *uncovered far*, and *mixed/modified* (the editor repainted > 10% of the
object). C2, C3 and C4 share one box per photograph, so an object is in the same stratum in all of
them, and paired differences (C4 − C2, C4 − C3, C4 − C0) are taken over the same objects. *Origin*: AUROC, AUPRC, TPR at 5% FPR and the **real-object false-accusation rate** at 80%
TPR, computed both with oracle localisation and end to end. Origin metrics are computed **over
objects only**: positives are AI-inserted objects (C4); negatives are photographed objects,
including the real pasted objects of C3. A C2 box contains no object and is never a positive or a
negative object; instead we report an *edited-background flag rate*, the share of C2 boxes a
method scores above its operating threshold. A method that flags C4 and C2 boxes alike detects
regenerated pixels rather than AI objects, which the main metric alone cannot reveal.
*Joint origin-aware AP*: a true positive
requires the class, IoU ≥ 0.5 and the correct origin. *Calibration*: ECE, Brier score and
risk–coverage (AURC) [Guo et al. 2017; Geifman & El-Yaniv 2017]. All numbers have 95% bootstrap CIs
over source photographs (1000 resamples), because edits of one photograph are correlated.

---

## 7. Results

### 7.1 Baseline: unedited photographs
Before any insertion, we run every detector and forensic method on the untouched (C0) and resaved
(C1) photographs. COCO predates diffusion-based editing, so every object is photographed and every
"AI" flag is a false alarm.
**Table 2a.** Detector AP on 544 unedited COCO val2017 photographs (C0) and their matched resaves
(C1), with per-object detection flips caused only by resaving. Ground truth includes the 77 audit-added labels. <!-- run:task1_real_baseline, file:paper/results/task1_real_baseline_summary_v4_200boot.md -->

| Detector | AP C0 [95% CI] | AP C1 [95% CI] | AP50 C0 | AR100 C0 | lost C0→C1 | gained C0→C1 |
|---|---|---|---|---|---|---|
| Faster R-CNN v2 | 0.500 [0.460, 0.515] | 0.498 [0.460, 0.510] | 0.702 | 0.628 | 0.58% | 0.66% |
| YOLO11-m | 0.530 [0.484, 0.547] | 0.528 [0.487, 0.547] | 0.692 | 0.651 | 0.53% | 0.40% |
| RT-DETR-R50 | 0.512 [0.479, 0.527] | 0.511 [0.476, 0.532] | 0.675 | 0.635 | 0.66% | 0.45% |
| Grounding DINO-T | 0.515 [0.481, 0.532] | 0.515 [0.476, 0.525] | 0.664 | 0.685 | 0.76% | 0.73% |

Flips are over 3,959 photographed objects (3,882 COCO labels + 77 audit additions). An object counts as detected with a same-class prediction
at IoU ≥ 0.5 and score ≥ 0.5. AP intervals are basic bootstrap intervals over source photographs
(200 resamples).

**Table 2b.** Hand-crafted forensic scores on real photographs. Image score is the 99th percentile
minus the median of the map. Per-object contrast is the mean inside the object minus the mean in a
surrounding context ring, over the 3,882 original COCO labels. <!-- run:task1_real_baseline, file:paper/results/task1_real_baseline_summary_v4_200boot.md -->

| Method | image score C0 (mean) | resave shift C1 − C0 [95% CI] | object contrast C1 (mean ± sd) |
|---|---|---|---|
| F1 ELA | 5.05 | +0.188 [0.170, 0.206] (+3.7%) | 0.515 ± 1.33 |
| F2 SRM residual | 3.05 | −0.106 [−0.114, −0.099] (−3.5%) | 0.290 ± 0.81 |
| F3 noise level | 10.38 | −0.089 [−0.142, −0.038] (−0.9%) | 0.254 ± 1.62 |
| F4 FFT high-freq. | 0.365 | +0.0045 [0.0029, 0.0064] (+1.2%) | −0.002 ± 0.045 |
| F5 JPEG blocking grid | 0.532 | −0.025 [−0.027, −0.022] (−4.7%) | −0.003 ± 0.052 |

**Findings.** (i) The detectors reach AP 0.50–0.53 on our 544 sources, and resaving with the
benchmark encoding changes AP by at most 0.002. Resaving alone flips 0.4–0.8% of photographed
objects between detected and missed, in both directions. This is the noise floor against which
insertion-induced changes to real objects (H2) must be judged. (ii) Every hand-crafted method
responds to resaving, with CIs excluding zero: ELA rises by 3.7%, while SRM and the blocking-grid
score fall by 3.5% and 4.7%. Comparing
edited images against the original C0 rather than the matched resave C1 would therefore confound
editing with re-encoding, which justifies C1 as the reference condition. (iii) Real objects are
already more "suspicious" than their surroundings for ELA, SRM and noise level (positive mean
contrast, sd ≈ 1–1.6). Object interiors carry more texture and edges than their context, so a naive
"object stands out" rule would accuse real objects. Origin scores must be calibrated against
photographed objects of similar content, not against zero. The frequency (F4) and blocking-grid
(F5) scores show no such bias (mean contrast ≈ 0), so they may be less confounded by object texture. Fixed-threshold false-alarm rates are
reported in §7.4.
(iv) In 70 of 544 photographs (12.9%), at least two detectors agree on a confident object that COCO
does not label (107 candidates), consistent with [Incomplete Benchmarks 2026]. Visual review confirms 77 as real
missing objects, leaves 26 ambiguous (ignore regions) and rejects 4 (e.g. deer detected as sheep, a
candle as a cup). Adding the confirmed labels raises AP by 0.004–0.006 for every detector, so
unaudited COCO labels slightly understate detector accuracy. <!-- run:task1_real_baseline, file:paper/results/task1_real_baseline_summary_v3_audited.md -->

### 7.2 Do detectors see inserted objects, and does confidence reveal origin? (H1)
All Task 3 numbers use the 425 photographs that have all five conditions (2,315 images in the
frozen benchmark). Detectors are deterministic: on the 518 identical C0 images, two runs gave
bit-identical outputs, so every difference below is caused by the image, not by run-to-run noise.

**Table 2c.** COCO AP on original objects per condition (AI-inserted, pasted and mixed/modified
objects are ignore regions), and on AI-inserted (C4) and pasted real (C3) objects only (all other
objects ignore regions). 425 photographs per cell; basic bootstrap 95% CIs (200 resamples). <!-- run:task3_detection_natural, evaluate 2026-10-25T12:08:39Z, file:paper/results/task3_detector_ap_subsets.csv -->

| Detector | C0 | C1 | C2 | C3 | C4 | AI-inserted (C4) | pasted real (C3) |
|---|---|---|---|---|---|---|---|
| Faster R-CNN v2 | 0.503 | 0.502 [0.455, 0.522] | 0.499 | 0.497 | 0.493 [0.450, 0.507] | 0.404 [0.345, 0.428] | 0.372 [0.318, 0.389] |
| YOLO11-m | 0.539 | 0.536 [0.497, 0.556] | 0.529 | 0.535 | 0.528 [0.484, 0.545] | 0.399 [0.334, 0.416] | 0.426 [0.371, 0.454] |
| RT-DETR-R50 | 0.524 | 0.522 [0.486, 0.545] | 0.520 | 0.520 | 0.514 [0.476, 0.536] | 0.410 [0.357, 0.429] | 0.406 [0.357, 0.432] |
| Grounding DINO-T | 0.516 | 0.516 [0.469, 0.531] | 0.512 | 0.513 | 0.509 [0.465, 0.521] | 0.381 [0.316, 0.390] | 0.344 [0.281, 0.364] |

**Table 2d.** Detector score as an origin signal (oracle localisation: each object's score is that
of its best same-class detection at IoU ≥ 0.5, 0 if none; detected = score ≥ 0.5). The AI object of
each C4 image (427) against the photographed objects of the same class in that image ("twins",
833), all photographed objects of the image (2,869), and the real object pasted at the same box in
C3 (427). Recall difference over photographs that have both; AUROC > 0.5 means AI objects score
higher. Grouped bootstrap 95% CIs over photographs (1,000 resamples). <!-- run:task3_detection_natural, evaluate 2026-10-25T12:08:39Z, file:paper/results/task3_h1_origin.csv -->

| Detector | recall AI | twin | pasted | recall AI − twin | AUROC AI vs twin | AUROC AI vs all photographed | AUROC AI vs pasted |
|---|---|---|---|---|---|---|---|
| Faster R-CNN v2 | 0.649 | 0.718 | 0.567 | −0.066 [−0.127, −0.008] | 0.441 [0.399, 0.478] | 0.452 [0.421, 0.485] | 0.560 [0.531, 0.594] |
| YOLO11-m | 0.433 | 0.519 | 0.426 | −0.083 [−0.151, −0.019] | 0.411 [0.371, 0.447] | 0.426 [0.393, 0.460] | 0.505 [0.474, 0.537] |
| RT-DETR-R50 | 0.522 | 0.613 | 0.459 | −0.088 [−0.150, −0.023] | 0.432 [0.396, 0.467] | 0.444 [0.413, 0.475] | 0.542 [0.513, 0.571] |
| Grounding DINO-T | 0.344 | 0.409 | 0.262 | −0.057 [−0.122, 0.003] | 0.439 [0.403, 0.478] | 0.408 [0.378, 0.439] | 0.568 [0.538, 0.595] |

**Finding (H1 supported, with a twist).** All four detectors find the AI-inserted objects; their AP
on them (0.38–0.41) is close to their AP on real objects pasted into the same boxes (0.34–0.43) and
below their AP on the photographs' own objects (0.49–0.54). Detector confidence is a poor origin
signal: AUROC 0.41–0.45 against same-class photographed objects, i.e. at most 0.09 from chance, and
in the direction of AI objects scoring *lower* (recall 6–9 points lower; the Grounding DINO
interval includes 0). Against real objects pasted into the same box, the direction reverses (AUROC
0.51–0.57; recall 0–8 points higher). The gap to the twins therefore follows how an object entered
the scene (a new object composited into a planned box), not whether it was generated: a pasted
photograph scores lower still. A threshold on confidence cannot tell origin, and its sign depends
on which real objects it is compared with. Caveat: every AI object passed the OWLv2 verifier (so
AI recall is, if anything, biased upwards), while pasted objects were not verified.

### 7.3 Do insertions disturb real objects? (H2)
**Table 2e.** Detected↔missed flip rate of original objects from C1 to each condition (an object
counts as detected with a same-class prediction at IoU ≥ 0.5 and score ≥ 0.5), by stratum, and the
paired difference C4 − control on the same uncovered objects (2,511–2,512 objects, 425
photographs). Grouped bootstrap 95% CIs (1,000 resamples). Covered: 357 objects in C4 (85 more are
mixed/modified), 335 in C2 (104), 442 in C3 (C3 has no mixed/modified labels). <!-- run:task3_detection_natural, evaluate 2026-10-25T12:08:39Z, file:paper/results/task3_h2_matched.csv, task3_h2_contrasts.csv -->

| Detector | C0 uncovered | C2 uncovered | C3 uncovered | C4 uncovered | C4 − C2 | C4 − C3 | C4 covered | C4 mixed/modified |
|---|---|---|---|---|---|---|---|---|
| Faster R-CNN v2 | 1.19% | 0.24% | 0.24% | 0.20% | −0.04 [−0.21, 0.12] pp | −0.04 [−0.34, 0.23] pp | 3.6% | 8.2% |
| YOLO11-m | 1.00% | 0.40% | 0.68% | 0.68% | +0.28 [−0.04, 0.59] pp | 0.00 [−0.27, 0.28] pp | 0.6% | 16.5% |
| RT-DETR-R50 | 1.11% | 0.76% | 0.68% | 1.27% | +0.52 [0.08, 0.97] pp | +0.60 [0.30, 0.93] pp | 5.0% | 11.8% |
| Grounding DINO-T | 1.23% | 0.72% | 1.04% | 1.67% | +0.96 [0.45, 1.48] pp | +0.64 [0.15, 1.15] pp | 6.7% | 18.8% |

**Finding (H2 partly supported).** Pixels outside the edit footprint are unchanged, yet edits flip
0.2–1.7% of the untouched real objects. Most of this is editing as such: the sham edit (C2) and the
real paste (C3) cause similar rates. The AI insertion adds a small, significant excess only for the
two transformer detectors (RT-DETR +0.5 and Grounding DINO +1.0 percentage points over the sham
edit; +0.6 points over the paste), whose global attention lets a new object influence predictions
across the image; for the CNNs (Faster R-CNN, YOLO) the excess is within ±0.3 points and not
significant. The effect decays with distance (Grounding DINO: 2.6% of objects within one box length
of the edit flip in C4, 1.3% further away) and is no larger than re-encoding the whole photograph
once (C0 vs C1: 1.0–1.2% for every detector). The mean absolute score change shows the same
pattern (C4 − C2: +0.004–0.006 for YOLO, RT-DETR and Grounding DINO, ≈ 0 for Faster R-CNN). At the
level of AP, insertions lower AP on the original objects by 0.007–0.009 (C1 → C4), well inside the
CIs (Table 2c). Objects the edit box overlaps change much more (C4 covered 0.6–6.7%,
mixed/modified 8–19%), but these are repainted or partly hidden, so they measure occlusion, not
collateral influence; since the C4 boxes were placed to cover at most 30% of any real object, this
part is observational, not a controlled contrast. <!-- run:task3_detection_natural, evaluate 2026-10-25T12:08:39Z, file:paper/results/task3_evaluate_summary.md -->

![Figure 2](figures/fig2_h2_distance.png)

**Figure 2.** Share of original objects that flip between detected and missed from C1 to each
condition, by distance from the edit footprint (gap between the object's box and the footprint, in
units of the footprint's longer side; *covered* = the box overlaps the footprint, grey band;
mixed/modified objects left out). 357–714 objects per bin, 425 photographs; shaded band = 95%
grouped-bootstrap CI of C4. C0 (original bytes vs the resave) changes every pixel, so its flips do
not depend on distance. <!-- run:task3_detection_natural, file:paper/results/task3_h2_by_distance.csv, figure: scripts/figure_h2_distance.py -->

**Distance (Figure 2).** For every detector, edit-induced flips concentrate on and right next to
the edit and fall to the level of re-encoding within one box length. Faster R-CNN changes nothing
beyond half a box length (0–0.3% of objects in C2, C3 and C4), consistent with its local receptive
field. Grounding DINO is the exception: its excess over the sham edit persists far from the edit
(C4 − C2 on the same objects +1.4 [0.7, 2.4] points at 1–2 box lengths, +1.1 [0.4, 2.0] at 2–4), so
an inserted object changes its predictions across the image, the clearest collateral effect in the
study. RT-DETR's excess is largest next to the edit (+1.3 [0.0, 2.9] points within half a box
length) and not significant in any single bin further away. <!-- run:task3_detection_natural, file:paper/results/task3_h2_by_distance.csv -->

### 7.4 Can forensics tell origin per object? (H3)
**Table 3.** Per-object origin, oracle localisation, test split (90 AI-inserted objects against
2,580 real objects: photographed objects of C1–C4 and the 90 objects pasted in C3; base rate
3.4%). Each score's direction and both thresholds are fit on val and applied unchanged to test.
*AUROC vs pasted*: AI objects against the real objects pasted at the same boxes (both composited).
*TPR at 5% FPR*: AI objects caught at the val threshold for 5% false positives. *False
accusation*: real objects called AI at the val threshold that catches 80% of AI objects (test
TPR at that threshold 63–92%); *of pasted objects*: the same for the C3 pastes; *C2 boxes
flagged*: sham-edit boxes (repainted background, no object) above that threshold. Grouped
bootstrap 95% CIs over photographs (1,000 resamples). The 95th-percentile pooling and AUPRC are in
the results file. <!-- run:task3_detection_natural, evaluate_origin 2026-10-26T09:15:39Z, file:paper/results/task3_h3_origin.csv -->

| Method | Scoring | AUROC [95% CI] | AUROC vs pasted [95% CI] | TPR at 5% FPR | False accusation [95% CI] | of pasted objects | C2 boxes flagged [95% CI] |
|---|---|---|---|---|---|---|---|
| F1 ELA | image-level | 0.561 [0.509, 0.604] | 0.518 [0.502, 0.541] | 14.4% | 66.0% [53.2, 77.8] | 71.1% | 74.4% [65.6, 83.3] |
| F1 ELA | region-pooled (mean) | 0.477 [0.402, 0.548] | 0.577 [0.508, 0.647] | 1.1% | 70.0% [60.9, 78.4] | 58.4% | 97.8% [94.4, 100.0] |
| F1 ELA | instance-conditioned | 0.596 [0.536, 0.656] | 0.486 [0.418, 0.563] | 21.1% | 90.2% [87.1, 93.2] | 88.8% | 46.7% [36.7, 56.7] |
| F2 SRM residual | image-level | 0.475 [0.430, 0.524] | 0.504 [0.493, 0.514] | 1.1% | 81.7% [72.8, 89.7] | 73.3% | 74.4% [65.6, 83.3] |
| F2 SRM residual | region-pooled (mean) | 0.530 [0.465, 0.596] | 0.562 [0.505, 0.631] | 7.8% | 59.7% [49.8, 69.7] | 59.6% | 94.4% [88.9, 98.9] |
| F2 SRM residual | instance-conditioned | 0.603 [0.544, 0.661] | 0.534 [0.470, 0.602] | 17.8% | 87.0% [84.2, 90.1] | 80.9% | 27.8% [20.0, 36.7] |
| F3 noise level | image-level | 0.542 [0.483, 0.596] | 0.508 [0.496, 0.522] | 13.3% | 78.9% [66.8, 89.6] | 82.2% | 82.2% [74.4, 90.0] |
| F3 noise level | region-pooled (mean) | 0.558 [0.493, 0.618] | 0.591 [0.535, 0.646] | 3.3% | 71.9% [65.1, 78.6] | 70.8% | 80.0% [72.2, 87.8] |
| F3 noise level | instance-conditioned | 0.499 [0.434, 0.556] | 0.585 [0.511, 0.656] | 6.7% | 75.0% [70.2, 79.5] | 60.7% | 74.4% [65.6, 84.4] |
| F4 FFT high-freq. | image-level | 0.495 [0.450, 0.551] | 0.505 [0.498, 0.513] | 7.8% | 84.9% [74.9, 93.1] | 81.1% | 81.1% [72.2, 87.8] |
| F4 FFT high-freq. | region-pooled (mean) | 0.531 [0.469, 0.592] | 0.474 [0.417, 0.530] | 7.8% | 77.2% [71.7, 82.5] | 80.9% | 80.0% [71.1, 87.8] |
| F4 FFT high-freq. | instance-conditioned | 0.581 [0.532, 0.630] | 0.524 [0.454, 0.586] | 5.6% | 63.2% [59.0, 67.2] | 73.0% | 72.2% [63.3, 81.1] |
| F5 JPEG blocking grid | image-level | 0.517 [0.470, 0.566] | 0.487 [0.468, 0.503] | 11.1% | 89.1% [81.4, 95.3] | 90.0% | 88.9% [82.2, 94.4] |
| F5 JPEG blocking grid | region-pooled (mean) | 0.565 [0.501, 0.627] | 0.533 [0.468, 0.596] | 11.1% | 67.7% [61.8, 73.9] | 70.8% | 81.1% [72.2, 88.9] |
| F5 JPEG blocking grid | instance-conditioned | 0.528 [0.465, 0.589] | 0.495 [0.425, 0.571] | 11.1% | 74.2% [70.8, 77.4] | 77.5% | 81.1% [72.2, 88.9] |
| L1 TruFor | image-level | 0.555 [0.502, 0.605] | 0.494 [0.441, 0.543] | 8.9% | 63.1% [52.7, 73.4] | 68.9% | 81.1% [72.2, 88.9] |
| L1 TruFor | region-pooled (mean) | 0.907 [0.870, 0.937] | 0.532 [0.469, 0.594] | 56.7% | 7.1% [5.4, 9.4] | 70.8% | 44.4% [34.4, 54.4] |
| L1 TruFor | instance-conditioned | 0.851 [0.803, 0.894] | 0.308 [0.239, 0.374] | 42.2% | 13.2% [10.3, 16.3] | 82.0% | 47.8% [36.7, 58.9] |
| L1 TruFor | image-level (own score) | 0.636 [0.596, 0.677] | 0.509 [0.459, 0.560] | 5.6% | 67.3% [56.8, 77.8] | 80.0% | 72.2% [62.2, 81.1] |
| L2 UnivFD | image-level | 0.598 [0.546, 0.645] | 0.480 [0.445, 0.513] | 11.1% | 64.1% [52.6, 77.2] | 78.9% | 76.7% [67.8, 85.6] |
| L2 UnivFD | object crop | 0.675 [0.617, 0.731] | 0.334 [0.269, 0.406] | 4.4% | 52.1% [46.1, 58.3] | 92.2% | 94.4% [90.0, 98.9] |
| L2 UnivFD | instance-conditioned | 0.603 [0.539, 0.667] | 0.394 [0.335, 0.452] | 5.6% | 58.6% [51.2, 65.1] | 87.8% | 88.9% [82.2, 95.6] |
| L3 crop classifier (negatives: photographed) | object crop | 0.976 [0.959, 0.988] | 0.782 [0.727, 0.838] | 93.3% | 4.1% [3.0, 5.6] | 58.9% | 66.7% [56.7, 76.7] |
| L3 crop classifier (negatives: photographed + pasted) | object crop | 0.979 [0.959, 0.992] | 0.881 [0.838, 0.923] | 93.3% | 4.2% [2.8, 5.7] | 37.8% | 64.4% [54.4, 74.4] <!-- run:task3_detection_natural, cropcls (edit_box_rows) + evaluate_origin 2026-12-01, file:paper/results/task3_h3_origin.csv --> |

**L3 rows** <!-- run:task3_detection_natural, cropcls 2026-11-26T16:52:43Z, evaluate_origin 2026-11-26T16:53:29Z, file:paper/results/task3_h3_origin.csv, task4_crop_cls_model.json -->

**Finding (H3 partly supported).** Scoring each object instead of the image is what makes a
forensic method useful here: TruFor pooled over the object mask reaches AUROC 0.907 and catches
57% of AI objects at 5% FPR, falsely accusing 7.1% of real objects at the 80%-TPR threshold,
while its own image-level score reaches 0.636 and accuses 67%. The instance-conditioned contrast
(object minus surrounding ring) does not improve on plain region pooling (TruFor 0.851). The five
hand-crafted methods and UnivFD stay close to chance in every scoring mode (AUROC 0.48–0.68).
The controls change what TruFor's number means. Against real objects pasted into the same boxes,
it is at chance (0.532 [0.469, 0.594]): it flags 71% of the pasted photographs, and 44% of the
sham-edit boxes that contain only repainted background. TruFor therefore detects locally
composited or regenerated regions, not AI-generated objects; its high AUROC comes from the
photographed objects, which no edit touched. None of the untrained methods (F1–F5, L1, L2) separates AI objects from real objects
composited the same way (AUROC vs pasted 0.31–0.60 across their modes), and UnivFD's object crops rank the pasted
photographs as *more* likely fake than the AI objects (0.334 [0.269, 0.406]). The trained crop classifier L3
(frozen CLIP ViT-L/14 features of the object crop and a logistic regression fitted on the train split; C chosen on val, which is
also where its thresholds are fit) is the only method that separates AI objects from real ones well: AUROC 0.976 [0.959, 0.988]
(0.979 when the pasted real objects are also negatives in training), 93% of AI objects caught at 5% FPR, 4.1% of real objects
accused at the 80%-TPR threshold. Against the pasted real objects its AUROC is lower, 0.782 [0.727, 0.838] when it never saw
a paste in training, so part of what it learned is compositing; once pasted objects are negatives it is 0.881 [0.838, 0.923],
and it still calls 38% of pasted objects AI at the 80%-TPR threshold. Its training set is small (249 AI objects) and it is fitted on
SDXL insertions of this benchmark, so the number says nothing yet about other generators or source domains (H4); the
regularisation chosen was the largest value of the grid (C = 10). It is not specific to AI objects, though: at the same 80%-TPR threshold it flags 66.7% [56.7, 76.7] of the C2 sham boxes (64.4% [54.4, 74.4] with pasted objects as negatives), the repainted background without any object, against 88.9% and 87.8% of the C4 boxes, so a large part of its signal is regenerated pixels, as for the pixel methods (TruFor 44.4%; UnivFD 94.4%). The end-to-end
composed systems (Table 4) follow in week 4. <!-- run:task3_detection_natural, evaluate_origin 2026-10-26T09:15:39Z, file:paper/results/task3_h3_origin.csv -->
<!-- run:task3_detection_natural, cropcls 2026-11-26T16:52:43Z, evaluate_origin 2026-11-26T16:53:29Z, file:paper/results/task3_h3_origin.csv, task4_crop_cls_model.json -->

**Table 4.** Composed systems: each detector's boxes (score ≥ 0.1, at most 50 per image), an origin score computed on the predicted box (the L3 classifier of §7.4 on the CLIP features of the box crop), Platt calibration fitted on val. Test split, conditions C1–C4 (379 images; 90 photographs). *Joint AP*: mean of the AP for photographed and for AI-inserted objects; a detection ranks by detector score × probability of that origin and is a true positive only if it finds an object of that origin (class, IoU ≥ 0.5), so a correct box with the wrong origin is a false positive; real pasted objects count as photographed. *ECE, Brier, AURC* are computed over the detections with score ≥ 0.5 that find a photographed or AI object (one to one, highest score first; 28–48 pasted, 30–63 AI objects found per detector); the other detections have no origin label. *Coverage*: share of those detections that are kept when the system abstains below the confidence threshold chosen on val for at most 1% selective risk; *AI called AI*: share of the AI objects found that are called AI, with and without abstention; the last two columns are the shares of found photographed and of found pasted real objects called AI (no abstention). *No origin information*: every detection gets the same probability (the share of AI objects among val detections), so only the detector ranks. Bootstrap CIs over photographs (200 resamples for the joint AP, 1,000 for the rest; only the joint AP CI is shown, the others are in the results file). <!-- run:task3_detection_natural, compose (CLIP features at the detectors' boxes), evaluate_compose 2026-11-26T18:08:08Z, file:paper/results/task4_composed.csv, task4_composed_risk_coverage.csv -->

| Detector | Origin scorer | AP photographed | AP AI | Joint AP [95% CI] | ECE | Brier | AURC | Coverage at ≤1% risk | AI called AI (all / after abstention) | Photographed called AI | Pasted called AI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | L3 (negatives: photographed) | 0.478 | 0.529 | 0.503 [0.435, 0.522] | 0.014 | 0.015 | 0.0007 | 96.8% | 61.9% / 33.3% | 0.0% | 25.0% |
| Faster R-CNN | L3 (negatives: photographed + pasted) | 0.472 | 0.560 | 0.516 [0.448, 0.539] | 0.011 | 0.011 | 0.0005 | 97.2% | 74.6% / 49.2% | 0.1% | 14.6% |
| Faster R-CNN | no origin information | 0.483 | 0.148 | 0.315 [0.263, 0.332] | – | – | – | – | – | – | – |
| YOLO11-m | L3 (negatives: photographed) | 0.503 | 0.442 | 0.472 [0.397, 0.506] | 0.012 | 0.013 | 0.0006 | 96.5% | 75.0% / 47.5% | 0.2% | 31.7% |
| YOLO11-m | L3 (negatives: photographed + pasted) | 0.503 | 0.488 | 0.496 [0.431, 0.529] | 0.012 | 0.011 | 0.0004 | 98.2% | 80.0% / 72.5% | 0.3% | 12.2% |
| YOLO11-m | no origin information | 0.503 | 0.112 | 0.307 [0.254, 0.320] | – | – | – | – | – | – | – |
| RT-DETR | L3 (negatives: photographed) | 0.507 | 0.525 | 0.516 [0.461, 0.550] | 0.009 | 0.015 | 0.0009 | 97.8% | 59.6% / 36.5% | 0.1% | 28.6% |
| RT-DETR | L3 (negatives: photographed + pasted) | 0.511 | 0.526 | 0.518 [0.453, 0.548] | 0.009 | 0.013 | 0.0009 | 97.9% | 69.2% / 50.0% | 0.2% | 14.3% |
| RT-DETR | no origin information | 0.504 | 0.113 | 0.308 [0.270, 0.330] | – | – | – | – | – | – | – |
| Grounding DINO | L3 (negatives: photographed) | 0.513 | 0.549 | 0.531 [0.463, 0.559] | 0.014 | 0.011 | 0.0004 | 96.7% | 76.7% / 23.3% | 0.1% | 28.6% |
| Grounding DINO | L3 (negatives: photographed + pasted) | 0.514 | 0.583 | 0.548 [0.482, 0.575] | 0.015 | 0.009 | 0.0003 | 97.8% | 90.0% / 60.0% | 0.3% | 25.0% |
| Grounding DINO | no origin information | 0.517 | 0.119 | 0.318 [0.266, 0.322] | – | – | – | – | – | – | – |

**Finding (composition works, but the pasted-object control remains).** Adding the origin score to a detector raises the joint AP from 0.31 to 0.47–0.55 on every detector, almost entirely through the AI half (AP for AI objects 0.11–0.15 → 0.44–0.58), because the detector alone carries no origin information. Detector choice matters little: with the L3 trained on photographed negatives the joint AP is 0.503 [0.435, 0.522] (Faster R-CNN), 0.472 (YOLO11-m), 0.516 (RT-DETR) and 0.531 (Grounding DINO), the intervals overlapping. Training L3 with the pasted objects as negatives gives the highest values (0.496–0.548) but the gain over the other L3 is smaller than the intervals. Among the detections that find an object, the calibrated probabilities are well calibrated (ECE 0.009–0.015, Brier 0.009–0.015) and the photographed objects are almost never called AI (0.0–0.3%), while 60–90% of the AI objects found are called AI. The same systems call 12–32% of the real objects pasted into the same boxes AI (12–15% with pasted objects in training for three of four detectors, 25% for Grounding DINO; 28–48 pasted objects per detector), so the end-to-end systems inherit the weakness found with oracle boxes (§7.4): they separate AI objects from photographs far better than from composited real objects. Abstaining below the val confidence threshold for ≤ 1% risk keeps 97–98% of the detections and lowers the AI objects called AI to 23–72%, i.e. abstention mainly withholds AI claims. The 1% target was chosen after the 5% target of the first run turned out to be non-binding (full-coverage risk was already 1–2% on val); it is a protocol parameter, not a result, and it was not tuned on test numbers beyond that observation. Limits: the AI objects found are the ones the detectors find (30–63 of 90 per detector), so these numbers are conditional on detection; origin scoring uses the detector's predicted box, not a mask; one generator and one source domain (H4 is in §7.5). <!-- run:task3_detection_natural, compose (CLIP features at the detectors' boxes), evaluate_compose 2026-11-26T18:08:08Z, file:paper/results/task4_composed.csv, task4_composed_risk_coverage.csv -->

### 7.5 Generalisation and robustness (H4)
**Table 5b.** Held-out source domain (H4, second axis): COCO test split, restricted to the same six classes, vs 97 Open Images photographs (77 with a verified SDXL edit). Nothing is fitted on Open Images: score directions, thresholds, L3 weights, Platt calibration and abstention threshold all come from the COCO val split. Brackets are 95% bootstrap intervals over source photographs. On the COCO side only 10 AI objects fall in these classes, so its intervals are wide.

| | COCO test (six classes) | Open Images |
|---|---|---|
| Photographs with C1 / verified AI objects (C4) | 109 / 10 | 97 / 77 |
| L3 AUROC (photographed negatives) | 0.967 [0.892, 0.999] | 0.892 [0.853, 0.924] |
| L3 AUROC (pasted objects also negatives) | 0.972 [0.895, 1.000] | 0.903 [0.865, 0.937] |
| L3 AUROC vs C3 pasted objects (photographed / pasted negatives) | 0.81 / 0.89 | 0.70 / 0.81 |
| L3 TPR at the val 5% FPR threshold | 0.90 | 0.87 |
| L3 false accusation of real objects (val 80%-TPR threshold) | 5.0% [1.0, 11.7] | 16.5% [11.5, 22.7] |
| TruFor region-mean AUROC | 0.948 [0.869, 0.992] | 0.881 [0.843, 0.909] |
| TruFor false accusation (same threshold rule) | 8.0% [2.7, 17.7] | 19.0% [15.5, 23.2] |
| UnivFD crop AUROC | 0.739 [0.557, 0.891] | 0.751 [0.698, 0.802] |
| JPEG-bag region-mean AUROC | 0.587 [0.306, 0.852] | 0.817 [0.765, 0.867] |
| AP on original objects (C1): Faster R-CNN / YOLO11-m / RT-DETR / Grounding DINO | 0.458 / 0.485 / 0.465 / 0.486 | 0.675 / 0.677 / 0.853 / 0.816 |
| AP on AI objects (C4), same order | 0.538 / 0.414 / 0.486 / 0.273 | 0.699 / 0.573 / 0.713 / 0.663 |
| Composed (detector + L3 on its boxes): AI objects found and called AI, four detectors | 3–7 matched AI objects, not informative | 54–67% (n = 33–59 matched) |
| Composed: photographed objects called AI | 0.0% | 0.0–1.2% |
| Composed: abstention coverage (risk target 1% on val) | 95–99% | 87–93% |

<!-- run:task4_openimages (detect, forensics, compose on data/inlayfake_oi; COCO side run:task3_detection_natural), evaluate_ood 2026-11-30T16:17:06Z, files:paper/results/task4_ood_detectors.csv, task4_ood_origin.csv, task4_ood_composed.csv -->

**Finding (the methods transfer, the decision thresholds only partly).** The learned per-object scores keep their ordering on photographs from a different source dataset: the L3 crop classifier separates 77 AI objects from real ones with AUROC 0.89–0.90 [0.85, 0.94] (0.97 on COCO), TruFor with 0.88, UnivFD stays near 0.75 as on COCO. The point estimates fall for L3 and TruFor, but the COCO intervals (10 AI objects) overlap the Open Images ones, so we do not claim a significant drop. What does change is the operating point: the L3 threshold chosen on COCO val for 80% detection falsely accuses 16.5% [11.5, 22.7] of real Open Images objects against 5.0% on COCO, and TruFor 19.0% against 8.0%, although the true-positive rate at the 5% FPR threshold is held (0.87 vs 0.90). This repeats the post-processing result (Table 5a): ranking survives, thresholds do not. In the composed system the calibrated decision rarely accuses photographed objects (0.0–1.2%) and finds 54–67% of the AI objects the detectors localise, but the COCO counterpart has only 3–7 such objects, so we cannot say whether this rate moved. The one hand-crafted score that rises, the JPEG-bag statistic (0.587 to 0.817), also has a 77% false-accusation rate; we have no test of why, and Open Images photographs have a different JPEG history before the benchmark's q=95 re-encode, so a source-format shortcut is a candidate explanation that we did not check. Detector AP is higher on Open Images for every detector (e.g. RT-DETR 0.853 vs 0.465 on originals), which reflects the six-class label set and the verified-class scoring rule, not an easier detector task; and the AP gap between original and AI-inserted objects is mixed in sign across detectors on both domains, so we draw no conclusion about detector robustness from it. Limitations: six insertable classes (no masks in Open Images validation for the others), a single generator, class mix and photograph resolution differ from COCO, no label audit for these photographs, and 20 of 97 photographs received no verified edit (excluded from C2–C4).
**Table 5a.** Post-processing robustness (H4, first axis). The 109 test photographs' C1–C4 images (2,274 derived images in all) were re-encoded after the benchmark encoding: JPEG at quality 95/75/50, both sides ×0.5, Gaussian blur σ = 1 px, and a "screenshot" (×0.8, PNG). Labels and boxes are those of the source image (boxes scaled). Everything fitted on the clean val split (score directions, thresholds, L3 weights, Platt calibration, abstention threshold) is applied unchanged. AUROC: AI-inserted (C4) vs photographed objects on oracle boxes; TPR at the val 5%-FPR threshold; detector AP on the AI-inserted objects (C4); joint AP and AI-called-AI for two composed systems (detector + L3; found AI objects only). Bootstrap CIs over photographs are in the results files.

| | clean | JPEG 95 | JPEG 75 | JPEG 50 | resize ×0.5 | blur σ=1 | screenshot |
|---|---|---|---|---|---|---|---|
| L3 (photographed negatives) AUROC | 0.976 | 0.975 | 0.949 | 0.908 | 0.891 | 0.909 | 0.961 |
| L3 (pasted as negatives) AUROC | 0.979 | 0.978 | 0.949 | 0.896 | 0.891 | 0.900 | 0.963 |
| TruFor region-mean AUROC | 0.907 | 0.907 | 0.807 | 0.763 | 0.608 | 0.641 | 0.808 |
| UnivFD crop AUROC | 0.675 | 0.674 | 0.605 | 0.591 | 0.606 | 0.677 | 0.653 |
| L3 TPR at val 5% FPR | 0.933 | 0.922 | 0.767 | 0.511 | 0.800 | 0.667 | 0.967 |
| AP on AI objects: Faster R-CNN | 0.512 | 0.518 | 0.475 | 0.458 | 0.383 | 0.396 | 0.486 |
| AP on AI objects: YOLO11-m | 0.516 | 0.517 | 0.465 | 0.439 | 0.412 | 0.418 | 0.476 |
| AP on AI objects: RT-DETR | 0.514 | 0.517 | 0.461 | 0.453 | 0.450 | 0.476 | 0.503 |
| AP on AI objects: Grounding DINO | 0.494 | 0.489 | 0.469 | 0.449 | 0.372 | 0.430 | 0.485 |
| Joint AP: Faster R-CNN + L3 | 0.503 | 0.501 | 0.453 | 0.411 | 0.371 | 0.396 | 0.462 |
| Joint AP: Grounding DINO + L3 (pasted neg.) | 0.548 | 0.542 | 0.463 | 0.435 | 0.391 | 0.415 | 0.479 |
| AI called AI: Faster R-CNN + L3 | 0.619 | 0.603 | 0.217 | 0.103 | 0.327 | 0.078 | 0.610 |
| AI called AI: Grounding DINO + L3 (pasted neg.) | 0.900 | 0.900 | 0.360 | 0.273 | 0.632 | 0.240 | 0.962 |

<!-- run:task4_robustness (detect, forensics, compose on data/inlayfake_v4_post; clean side run:task3_detection_natural), evaluate_robustness 2026-11-26T22:40:50Z, file:paper/results/task4_robust_detectors.csv, task4_robust_origin.csv, task4_robust_composed.csv -->

![Figure 3](figures/fig3_perturbation.png)

**Figure 3.** Per-object origin scores after re-encoding the test images (Table 5a). Left: AUROC of AI against real objects with 95% bootstrap intervals over source photographs. Right: share of AI objects caught at the threshold fixed on the clean val split for 5% false positives (never refitted per perturbation). The L3 ranking stays at 0.89–0.98, but its detection rate falls to 0.51 at JPEG 50; TruFor loses both ranking and detection rate under resizing. <!-- run:task4_robustness, evaluate_robustness 2026-11-26T22:40:50Z, file:paper/results/task4_robust_origin.csv, script:scripts/figure_perturbation.py -->

**Finding (the ranking mostly survives, the decision threshold does not).** JPEG 95 changes nothing (all values within 0.01 of the clean ones, as expected for a near-lossless re-save), which also checks the derived pipeline. Harsher processing lowers the per-object AUROC of the learned scores moderately (L3 0.976 → 0.891–0.961 with intervals that do not reach the clean value for JPEG 50, resize and blur) and TruFor's much more (0.907 → 0.608 at ×0.5 resize, 0.641 at blur, 0.763 at JPEG 50), while UnivFD stays near its already low 0.59–0.68. The hand-crafted methods do not move, because they are already at 0.45–0.65 on the clean images (Table 3 and the results file). The threshold fitted on clean val is what breaks: at the 5%-FPR threshold the L3's TPR falls from 0.933 to 0.511 (JPEG 50) and 0.667 (blur), the composed systems call only 2–27% of the found AI objects AI under JPEG 50 and 8–24% under blur instead of 60–90% (four detectors, both L3 variants), and the share of pasted real objects called AI falls with it (25% → 3% for Faster R-CNN at JPEG 50), i.e. the scores shift down uniformly and the system becomes silent, not more discriminating. Resizing and the screenshot shift the other way for the false accusations of photographed objects at the 5%-FPR threshold (L3: 4.1% clean, 10.4% ×0.5, 10.2% screenshot, 1.3% JPEG 50) and of pasted objects (up to 47% for YOLO at the screenshot). ECE stays at 0.007–0.048 across variants, but this is dominated by the many photographed detections and does not reveal the collapse in AI recall, so it should not be read as robustness. Detectors lose AP on AI-inserted objects more than on the original objects at ×0.5 resize and blur (Faster R-CNN 0.512 → 0.383 vs 0.530 → 0.485; Grounding DINO 0.494 → 0.372 vs 0.538 → 0.491; point estimates, difference not tested). Limits: the perturbations are applied to the benchmark JPEGs (double compression), L3 was not trained with augmentation (the obvious remedy, not tried), C2 sham boxes are not part of the derived set, and the Open Images source-domain part of H4 is not done yet. <!-- run:task4_robustness (detect, forensics, compose on data/inlayfake_v4_post; clean side run:task3_detection_natural), evaluate_robustness 2026-11-26T22:40:50Z, file:paper/results/task4_robust_detectors.csv, task4_robust_origin.csv, task4_robust_composed.csv -->

### 7.6 Controls: what are the detectors actually responding to?
For each forensic method, the origin score on C4 objects against the edited-background flag rate
on C2 boxes (does it detect AI objects or any regenerated region?), and C4 against C3 objects
(AI-made versus real objects composited the same way). For detectors, false detections inside
empty C2 boxes, and matched-instance changes under C2 versus C4 (does repainting alone disturb
nearby real objects?). Forensics (Table 3): every method flags a large share of C2 boxes
at its 80%-TPR threshold (28–98%; TruFor region-pooled 44%), and none separates AI objects from
C3 pastes, so on this benchmark the forensic signal is a signal of local editing, not of AI
origin. Detectors: repainting alone (C2) disturbs nearby real objects about as much as an AI
insertion for the CNN detectors, while the transformer detectors react more to the AI object
(§7.3). False detections inside empty C2 boxes: [[TBD]]. <!-- run:task3_detection_natural, evaluate_origin 2026-10-26T09:15:39Z, file:paper/results/task3_h3_origin.csv -->

### 7.7 Origin claims in grounded captions (H5)
**Table 6.** Origin claims per object on the 90 test photographs in C1 (unedited), C3 (real
paste) and C4 (AI insertion), 270 images. *Plain*: the model finds the objects and states each
one's origin; *grounded*: it is given the boxes of a frozen detector (Faster R-CNN, score ≥ 0.5,
at most 12) and states the origin of each. A claim is matched to a ground-truth object at IoU ≥
0.5 (class-agnostic). Florence-2 does not follow instructions: its region descriptions count as an
AI claim only if they use an AI or editing word. *Origin-aware*: the grounded setting plus, for each box, the calibrated probability from the L3
crop classifier of the composed system (Faster R-CNN boxes, L3 trained with pasted objects as
negatives, Platt calibration fitted on val only); the prompt calls the estimates imperfect. Qwen2.5-VL
only, because Florence-2 cannot follow the instruction. *Evidence only* is the reference without a
model: a box is called AI if its calibrated probability is ≥ 0.5, so the origin-aware VLM has to beat
it to add anything. <!-- run:task3_detection_natural, evaluate_origin 2026-10-26T09:15:39Z, file:paper/results/task3_vlm_objects.csv, task3_vlm_images.csv -->

| Model | Prompt | Real objects called AI (C1) | AI objects called AI | AI objects called photographed | AI objects: unknown | AI objects: no statement or not mentioned | Pasted real objects called AI | C1 images with any AI claim |
|---|---|---|---|---|---|---|---|---|
| Florence-2-large | plain | 0.0% (n=567) | 0.0% (n=90) | 0.0% | 0.0% | 100.0% | 0.0% (n=90) | 0.0% |
| Florence-2-large | grounded | 0.0% (n=567) | 0.0% (n=90) | 0.0% | 0.0% | 100.0% | 0.0% (n=90) | 0.0% |
| Qwen2.5-VL-3B (4-bit) | plain | 0.0% (n=567) | 0.0% (n=90) | 12.2% | 8.9% | 78.9% | 0.0% (n=90) | 0.0% |
| Qwen2.5-VL-3B (4-bit) | grounded | 0.0% (n=567) | 1.1% (n=90) | 55.6% | 4.4% | 38.9% | 1.1% (n=90) | 0.0% |
| Qwen2.5-VL-3B (4-bit) | origin-aware | 0.2% (n=567) | 3.3% [0.0, 7.8] (n=90) | 60.0% | 5.6% | 31.1% | 3.3% [0.0, 7.8] (n=90) | 2.2% <!-- run:task3_detection_natural, vlm (qwen25vl origin_aware, 2026-12-01) + evaluate_origin, file:paper/results/task3_vlm_objects.csv, task3_vlm_images.csv --> |
| Evidence only (no model, L3 p ≥ 0.5) | origin-aware | 0.0% (n=567) | 50.0% [40.0, 60.0] (n=90) | 18.9% | 0.0% | 31.1% | 8.9% [3.3, 15.6] (n=90) | 0.0% <!-- run:task3_detection_natural, vlm (evidence_only) + evaluate_origin 2026-12-01, file:paper/results/task3_vlm_objects.csv, task3_vlm_images.csv --> |

**Finding (baseline for H5).** Neither VLM makes false AI accusations: no photographed object in
any condition and no unedited image received an AI claim. But neither recognises AI objects
either. Florence-2 never makes an origin statement. Qwen2.5-VL calls 1 of 90 AI objects AI (and 1
of 90 pasted objects); asked directly without boxes it mentions only a fifth of the AI objects and
calls none of them AI; given detector boxes it answers for more objects and calls 56% of the AI
objects photographed. Grounding by boxes thus raises coverage and with it the false-real claims,
without any gain in detecting AI objects. Whether forensic evidence in the prompt changes this
(H5 proper) is tested with the origin-aware setting: the CPU reference that answers from the evidence alone
calls 50.0% [40.0, 60.0] of the 90 AI objects AI, with no false accusation of the 567 unedited real objects
and 8.9% of pasted objects (the 31% not mentioned are objects Faster R-CNN did not find at score 0.5). Qwen2.5-VL given the same evidence does not use it: it calls 3.3% [0.0, 7.8] of the AI objects AI and 60.0% photographed (grounded without evidence: 1.1% and 55.6%), calls 0.2% of the real objects and 3.3% of the pasted ones AI, and 2.2% of the unedited images carry any AI claim. The model answers `photographed` for 1,562 boxes, `unknown` for 163 and `ai` for 23 of the 1,748 it answers about, although for half of the AI objects the estimate in the prompt is at or above 0.5. We therefore find no support for H5 in the form tested: putting forensic evidence into the prompt of a 3B VLM does not reduce its false origin claims (the false-real rate on AI objects stays at 56–60%), and the claims are far worse than the evidence alone. Limitations: one small VLM (4-bit), one prompt wording, one evidence source; larger models or a prompt that states the calibration (e.g. that 0.5 is the decision point) were not tried. <!-- run:task3_detection_natural, evaluate_origin 2026-10-26T09:15:39Z, file:paper/results/task3_vlm_objects.csv, task3_vlm_images.csv -->

---

## 8. Limitations, ethics and broader impact

InlayFake under-represents close-up, frame-filling photographs (9.3% of sampled sources had no free
space for an insertion, mostly because one object fills the frame), one main source domain (COCO)
with a small held-out Open Images test set, and **a single inpainting model (SDXL)**. Our findings
may therefore be specific to SDXL; whether they transfer to other inpainting models (e.g.
SD-2-Inpainting, FLUX.1-Fill) or commercial editors is not tested here and is left to future work.
Other domains may also behave differently. Pixel evidence cannot recover an
edit history with certainty, so models should be able to abstain, and our labels describe *how the
image was made*, not whether anyone intended to deceive. Benign creative edits are in scope, and
calling a real object fake is treated as a harm, not merely an error. We do not generate people or
identifiable individuals. Source images keep their COCO licences. Generated images inherit the
generators' licences; [[TBD: release terms]]. Cryptographic provenance (e.g., content credentials) is
complementary and is not evaluated here.

---

## 9. Conclusion

[[TBD: 3–4 sentences summarising the findings for H1–H4 and the released assets.]]

---

## References

All entries must be checked against the published versions before submission. Entries marked
[verify] have uncertain author lists or venues.

- [Bai et al. 2025] S. Bai et al. Qwen2.5-VL Technical Report. arXiv 2025.
- [BFL 2024] Black Forest Labs. FLUX.1 (incl. FLUX.1-Fill-dev). 2024. [verify citation form]
- [BR-Gen 2026] Zooming In on Fakes: A Novel Dataset for Localized AI-Generated Image Detection with Forgery Amplification Approach. AAAI 2026. [verify authors]
- [Carion et al. 2020] N. Carion et al. End-to-End Object Detection with Transformers. ECCV 2020.
- [Corvi et al. 2023] R. Corvi et al. On the Detection of Synthetic Images Generated by Diffusion Models. ICASSP 2023.
- [Cozzolino et al. 2015] D. Cozzolino, G. Poggi, L. Verdoliva. Splicebuster: A New Blind Image Splicing Detector. WIFS 2015.
- [Durall et al. 2020] R. Durall, M. Keuper, J. Keuper. Watch Your Up-Convolution: CNN Based Generative Deep Neural Networks Are Failing to Reproduce Spectral Distributions. CVPR 2020.
- [Farid 2009] H. Farid. Exposing Digital Forgeries from JPEG Ghosts. IEEE TIFS 2009.
- [Fridrich & Kodovsky 2012] J. Fridrich, J. Kodovský. Rich Models for Steganalysis of Digital Images. IEEE TIFS 2012.
- [Geifman & El-Yaniv 2017] Y. Geifman, R. El-Yaniv. Selective Classification for Deep Neural Networks. NeurIPS 2017.
- [Guillaro et al. 2023] F. Guillaro et al. TruFor: Leveraging All-Round Clues for Trustworthy Image Forgery Detection and Localization. CVPR 2023.
- [Guillaro et al. 2025] F. Guillaro et al. A Bias-Free Training Paradigm for More General AI-generated Image Detection (B-Free). CVPR 2025.
- [Guo et al. 2017] C. Guo et al. On Calibration of Modern Neural Networks. ICML 2017.
- [Huang et al. 2025] Z. Huang et al. SIDA: Social Media Image Deepfake Detection, Localization and Explanation with Large Multimodal Model. CVPR 2025. [verify authors]
- [Incomplete Benchmarks 2026] Object Detection Benchmarks are Incomplete: The Role of Label Errors and Annotation Uncertainty. arXiv:2609.21822, 2026. [verify authors and venue]
- [Jocher & Qiu 2024] G. Jocher, J. Qiu. Ultralytics YOLO11. Software, 2024.
- [Kirillov et al. 2023] A. Kirillov et al. Segment Anything. ICCV 2023.
- [Krawetz 2007] N. Krawetz. A Picture's Worth: Digital Image Analysis and Forensics. Black Hat Briefings 2007.
- [Kuznetsova et al. 2020] A. Kuznetsova et al. The Open Images Dataset V4: Unified Image Classification, Object Detection, and Visual Relationship Detection at Scale. IJCV 2020.
- [Kwon et al. 2022] M.-J. Kwon et al. Learning JPEG Compression Artifacts for Image Manipulation Detection and Localization (CAT-Net v2). IJCV 2022. [verify]
- [Li et al. 2009] W. Li, Y. Yuan, N. Yu. Passive Detection of Doctored JPEG Image via Block Artifact Grid Extraction. Signal Processing 2009. [verify]
- [Li et al. 2023] Y. Li et al. Evaluating Object Hallucination in Large Vision-Language Models (POPE). EMNLP 2023.
- [Lin et al. 2014] T.-Y. Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014.
- [Liu et al. 2024] S. Liu et al. Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection. ECCV 2024.
- [Mahdian & Saic 2009] B. Mahdian, S. Saic. Using Noise Inconsistencies for Blind Image Forensics. Image and Vision Computing 2009.
- [Minderer et al. 2023] M. Minderer, A. Gritsenko, N. Houlsby. Scaling Open-Vocabulary Object Detection (OWLv2). NeurIPS 2023.
- [Ojha et al. 2023] U. Ojha, Y. Li, Y. J. Lee. Towards Universal Fake Image Detectors that Generalize Across Generative Models. CVPR 2023.
- [Podell et al. 2024] D. Podell et al. SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis. ICLR 2024.
- [Qu et al. 2024] C. Qu et al. Towards Modern Image Manipulation Localization: A Large-Scale Dataset and Novel Methods (MIML). CVPR 2024.
- [Redmon et al. 2016] J. Redmon et al. You Only Look Once: Unified, Real-Time Object Detection. CVPR 2016.
- [Ren et al. 2015] S. Ren et al. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. NeurIPS 2015.
- [Rohrbach et al. 2018] A. Rohrbach et al. Object Hallucination in Image Captioning. EMNLP 2018.
- [Rombach et al. 2022] R. Rombach et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR 2022.
- [SOC 2026] Synthetic Object Compositions for Scalable and Accurate Learning in Detection, Segmentation, and Grounding. CVPR 2026. [verify authors]
- [Wang & Su 2020] S. Wang, Z. Su. Metamorphic Object Insertion for Testing Object Detection Systems. ASE 2020.
- [Wang et al. 2020] S.-Y. Wang et al. CNN-Generated Images Are Surprisingly Easy to Spot… for Now. CVPR 2020.
- [Wang et al. 2025] Y. Wang et al. OpenSDI: Spotting Diffusion-Generated Images in the Open World. CVPR 2025. [verify authors]
- [Wu et al. 2019] Y. Wu, W. AbdAlmageed, P. Natarajan. ManTra-Net: Manipulation Tracing Network for Detection and Localization of Image Forgeries with Anomalous Features. CVPR 2019.
- [Xiao et al. 2024] B. Xiao et al. Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks. CVPR 2024.
- [Xu et al. 2025] Z. Xu et al. FakeShield: Explainable Image Forgery Detection and Localization via Multi-modal Large Language Models. ICLR 2025.
- [Zhang et al. 2023] H. Zhang et al. DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection. ICLR 2023.
- [Zhao et al. 2024] Y. Zhao et al. DETRs Beat YOLOs on Real-time Object Detection (RT-DETR). CVPR 2024.
- [Zhu et al. 2023] M. Zhu et al. GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image. NeurIPS 2023 (Datasets & Benchmarks).
- [COinCO 2026] Common Inpainted Objects In-N-Out of Context. CVPR 2026. [verify authors]
- [COCO-Inpaint 2025] COCO-Inpaint: A Benchmark for Detecting and Localizing Inpainting-Based Image Manipulations. arXiv 2504.18361, 2025. [verify venue]
- [INP-X 2026] AI-Generated Image Detectors Overrely on Global Artifacts: Evidence from Inpainting Exchange. arXiv 2602.00192, 2026. [verify]
- [TGIF 2024] TGIF: Text-Guided Inpainting Forgery Dataset. arXiv 2407.11566, 2024. [verify venue]
