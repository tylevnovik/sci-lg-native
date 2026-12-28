"""Build high-lexical-diversity scientific parity and benchmark corpora.

Saves:
- data/parity_corpus.bin : edge cases + diverse biomedical/clinical/CS abstracts (>3k unique types)
                           with official spaCy 3.7.5 FP32 reference outputs & doc.tensor.
- data/bench_corpus.bin  : 2,048 scientific documents (~100k+ tokens, >3k unique types) for
                           pure native C++/GPU benchmarking without Python tokenization noise.
- data/parity_texts.json / data/bench_texts.json : raw text lists for Python end-to-end tests.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import struct
import sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import spacy
from spacy.attrs import (
    DEP,
    ENT_IOB,
    ENT_TYPE,
    HEAD,
    ID,
    IS_SPACE,
    LEMMA,
    LOWER,
    MORPH,
    NORM,
    ORTH,
    POS,
    PREFIX,
    SENT_START,
    SHAPE,
    SPACY,
    SUFFIX,
    TAG,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def resolve_model_dir(model_dir: str | None) -> pathlib.Path:
    if model_dir:
        return pathlib.Path(model_dir).resolve()
    env_dir = os.environ.get("SCI_LG_MODEL_DIR")
    if env_dir:
        return pathlib.Path(env_dir).resolve()
    return spacy.util.get_package_path("en_core_sci_lg") / "en_core_sci_lg-0.5.4"

# Diverse biomedical, clinical, genomics, chemistry, physics, and CS sentences
BASE_SENTENCES = [
    "Aspirin inhibits platelet aggregation through irreversible acetylation of cyclooxygenase-1 serine residues in human blood samples.",
    "Vascular endothelial growth factor receptor blockade suppressed angiogenesis and reduced tumor volume in xenograft mouse models.",
    "Single-cell RNA sequencing revealed distinct subpopulations of exhausted CD8-positive T lymphocytes infiltrating pancreatic ductal adenocarcinomas.",
    "Patients receiving combination immunotherapy demonstrated significantly prolonged progression-free survival compared with standard platinum doublet chemotherapy.",
    "Whole-exome sequencing identified recurrent somatic missense mutations affecting the kinase domain of epidermal growth factor receptor.",
    "Histopathological examination showed extensive lymphocytic infiltration, focal necrosis, and elevated Ki-67 proliferation index throughout the biopsy specimen.",
    "Administration of dexamethasone attenuated interleukin-6 and tumor necrosis factor-alpha secretion by lipopolysaccharide-stimulated alveolar macrophages.",
    "Functional magnetic resonance imaging detected altered resting-state connectivity between the dorsolateral prefrontal cortex and hippocampus in schizophrenia.",
    "Cryo-electron microscopy resolved the heterotrimeric spike glycoprotein complex bound to angiotensin-converting enzyme 2 at 2.8 angstrom resolution.",
    "CRISPR-Cas9 mediated knockout of PD-L1 enhanced cytotoxic granule release and restored effector cytokine production in vitro.",
    "Pharmacokinetic profiling indicated rapid oral absorption, high plasma protein binding, and predominantly hepatic cytochrome P450 clearance.",
    "Meta-analysis of seventeen randomized controlled trials confirmed modest reductions in systolic blood pressure following sodium restriction.",
    "Mitochondrial membrane depolarization triggered cytochrome c release, apoptosome assembly, and sequential activation of caspase-9 and caspase-3.",
    "Gut microbiome dysbiosis correlated with impaired intestinal barrier integrity and elevated circulating zonulin concentrations in ulcerative colitis.",
    "Flow cytometric immunophenotyping quantified regulatory T cells expressing CD4, CD25, and nuclear transcription factor FOXP3.",
    "High-performance liquid chromatography coupled to tandem mass spectrometry quantified plasma metabolite concentrations with nanomolar sensitivity.",
    "Epigenetic silencing of tumor suppressor promoters via CpG island hypermethylation drives resistance to alkylating chemotherapeutic agents.",
    "Longitudinal cohort surveillance evaluated incidence rates of thromboembolic complications following orthopedic arthroplasty procedures.",
    "Double-stranded RNA intermediates activate retinoic acid-inducible gene I signaling, promoting type I interferon transcriptional induction.",
    "Mesenchymal stromal cells secreted extracellular vesicles enriched in microRNAs that accelerated cutaneous wound re-epithelialization.",
    "We trained a graph attention network for molecular property prediction on the scaffold-split Tox21 benchmark dataset.",
    "Transformer language models pretrained on masked biomedical abstracts achieved state-of-the-art micro-averaged F1 scores on named entity recognition.",
    "Contrastive representation learning aligns multi-modal chest radiographs with unstructured radiology reports without manual bounding-box supervision.",
    "Gradient-boosted decision trees outperformed regularized logistic regression across imbalanced electronic health record readmission cohorts.",
    "Quantized integer matrix multiplication exploits vector neural network instructions to accelerate transformer inference on commodity processors.",
    "Stochastic gradient descent with cosine annealing and decoupled weight decay stabilized optimization across deep residual convolutional architectures.",
    "Bayesian hierarchical modeling quantified uncertainty in regional incidence estimates under sparse diagnostic reporting regimes.",
    "Reinforcement learning agents optimized adaptive radiation fractionation schedules using simulated tumor oxygenation trajectories.",
    "Zero-shot cross-lingual transfer deteriorated substantially when domain-specific chemical nomenclature lacked subword vocabulary coverage.",
    "Ablation experiments demonstrated that layer normalization and residual skip connections prevented vanishing gradients during early training epochs.",
    "Differential scanning calorimetry revealed cooperative thermal unfolding transitions consistent with a two-state globular protein equilibrium.",
    "Nuclear magnetic resonance spectroscopy assigned backbone amide chemical shifts across isotopically labeled catalytic domain residues.",
    "Surface plasmon resonance measured sub-nanomolar equilibrium dissociation constants and slow off-rate kinetics for monoclonal antibody variants.",
    "X-ray diffraction patterns collected under cryogenic nitrogen streams indexed to an orthorhombic crystal lattice space group.",
    "Electrochemical impedance spectroscopy characterized charge-transfer resistance across nanostructured graphene oxide biosensor electrodes.",
    "Raman microscopy mapped spatial lipid-to-protein ratios inside living adipocytes without exogenous fluorescent labeling reagents.",
    "Enzymatic cascade reactions converted renewable lignocellulosic pentose sugars into high-purity bio-based platform chemicals.",
    "Molecular dynamics simulations sampled microsecond conformational transitions within the allosteric binding pocket of cyclin-dependent kinase 2.",
    "Isothermal titration calorimetry established entropy-driven hydrophobic binding between small-molecule inhibitors and bromodomain cavities.",
    "Microfluidic droplet encapsulation enabled high-throughput directed evolution screening of thermostable industrial esterase mutants.",
    "Preoperative coronary computed tomography angiography excluded obstructive stenosis in symptomatic patients presenting with atypical chest pain.",
    "Ambulatory polysomnography documented severe obstructive sleep apnea characterized by frequent nocturnal oxygen desaturation episodes.",
    "Endoscopic retrograde cholangiopancreatography facilitated biliary decompression and cytological brushing of suspicious hilar strictures.",
    "Neonatal intensive care admissions involving bronchopulmonary dysplasia exhibited prolonged mechanical ventilation and inhaled nitric oxide requirements.",
    "Ophthalmologic optical coherence tomography detected subtle intraretinal fluid accumulation preceding clinically visible macular edema.",
    "Cerebrospinal fluid oligoclonal immunoglobulin bands supported the clinical diagnosis of relapsing-remitting multiple sclerosis.",
    "Ultrasound-guided percutaneous liver biopsy confirmed macrovesicular steatosis, hepatocyte ballooning, and stage 3 bridging fibrosis.",
    "Cardiopulmonary exercise testing revealed blunted peak oxygen uptake and elevated ventilatory efficiency slopes in heart failure.",
    "Antimicrobial susceptibility testing uncovered carbapenem-resistant Klebsiella pneumoniae isolates harboring blaKPC plasmid-borne determinants.",
    "Electromyography demonstrated fibrillations, positive sharp waves, and neurogenic motor unit potentials consistent with axonal polyneuropathy.",
    "Population stratification was assessed via principal component analysis of common autosomal single nucleotide polymorphisms.",
    "Mendelian randomization analyses supported a causal relationship between elevated low-density lipoprotein cholesterol and coronary atherosclerosis.",
    "ATAC-seq chromatin accessibility profiling pinpointed distal enhancer elements interacting with hematopoietic lineage-determining transcription factors.",
    "Spatial transcriptomics localized fibrotic myofibroblast niches surrounding injured renal proximal tubular epithelial cells.",
    "Proteomic ubiquitylation enrichment revealed rapid proteasome-dependent degradation of cyclin B1 during mitotic exit.",
    "CRISPR interference screens uncovered synthetic lethal genetic interactions between DNA mismatch repair deficiency and Werner helicase.",
    "Phage display panning selected high-affinity single-domain nanobodies neutralizing conserved receptor-binding epitopes across sarbecoviruses.",
    "Liposome-encapsulated messenger RNA vaccines elicited durable germinal center B cell responses and neutralizing antibody titers.",
    "Optogenetic stimulation of parvalbumin-positive interneurons entrained gamma-frequency oscillations within primary somatosensory cortex.",
    "Patch-clamp electrophysiology recorded miniature excitatory postsynaptic currents showing decreased amplitude after glutamate receptor antagonism.",
    "Severe hypoglycemia provoked compensatory glucagon and epinephrine release, increasing hepatic glycogenolysis and peripheral lipolysis.",
    "Chronic kidney disease progression correlated strongly with urinary albumin-to-creatinine ratio and declining estimated glomerular filtration rate.",
    "Rheumatoid arthritis synovium exhibited pannus hyperplasia, neovascularization, and osteoclast-mediated subchondral bone erosion.",
    "Autoimmune thyroiditis frequently presents with elevated anti-thyroid peroxidase antibodies and subclinical primary hypothyroidism.",
    "Systemic lupus erythematosus flares featured complement hypocomplementemia, malar rash, and proliferative glomerular immune complex deposits.",
    "Diabetic peripheral neuropathy impairs nociceptive fiber conduction, predisposing elderly individuals to indolent plantar ulceration.",
    "Pulmonary embolism stratification integrates Wells clinical probability scores, D-dimer assays, and right ventricular echocardiographic strain.",
    "Ischemic stroke thrombolysis with recombinant tissue plasminogen activator requires strict exclusion of intracranial hemorrhage via non-contrast CT.",
    "Acute pancreatitis management prioritizes early goal-directed crystalloid resuscitation, multimodal analgesia, and enteral nutritional support.",
    "Pediatric febrile seizures typically resolve spontaneously without anticonvulsant prophylaxis or permanent neurodevelopmental sequelae.",
    "Biodegradable poly(lactic-co-glycolic acid) microspheres sustained local anesthetic release over seventy-two hours postoperatively.",
    "Zirconia-toughened alumina ceramics resisted hydrothermal aging while maintaining fracture toughness under cyclic orthopedic loading.",
    "Photocatalytic hydrogen evolution accelerated significantly after depositing atomically dispersed platinum cocatalysts onto graphitic carbon nitride.",
    "Perovskite photovoltaic devices achieved certified power conversion efficiencies exceeding twenty-five percent under simulated solar illumination.",
    "Superconducting quantum interference devices measured femtotesla biomagnetic fields generated by synchronous cortical neuron assemblies.",
    "Atmospheric aerosol optical depth retrievals revealed pronounced seasonal biomass burning plumes across equatorial continental basins.",
    "Oceanic thermohaline circulation models projected gradual weakening of meridional overturning transport under high-emission scenarios.",
    "Geochronological uranium-lead dating constrained metamorphic zircon overgrowths to the late Paleoproterozoic orogenic episode.",
    "Seismic ambient noise tomography imaged low-velocity magma reservoirs beneath active volcanic caldera structures.",
    "Exoplanet transmission spectroscopy detected water vapor absorption bands within hot Jupiter upper atmospheric layers.",
    "Statistical power calculations indicated 240 participants per arm would provide 90% power at a two-sided alpha of 0.05.",
    "Dr. Smith's team shouldn't've discarded baseline outliers before performing sensitivity analyses at 4 a.m.!",
    "Solutions contained 0.05% (w/v) Triton X-100 at 85±4.3 °C; see Fig. S1[a] and Table 2.",
    "Concentration reached 3.21e-7 µg ml−1 for α, β, IL-2, C57BL/6, and COVID‑19 samples (EGFR+).",
    "Didn't the blinded adjudicators verify whether the patient wasn't receiving concomitant warfarin or clopidogrel?",
    "Let's check if they're gonna analyze the C'm on protocol and whether it's gotta run on GPU.",
    "We evaluated BERT for named entity recognition on the CoNLL-2003 dataset and SQuAD question answering.",
    "Water (H2O), ethanol, DMSO, and saline controls were randomized across 96-well microplates in triplicate.",
    "Overall survival hazard ratio was 0.68 (95% CI: 0.54–0.85, log-rank P = 0.0007).",
    "Cells didn't survive hypoxia exceeding 48 h; necrosis and apoptosis both increased markedly.",
    "Isn't this molecule's half-life longer than 12 hours when formulated as a sustained-release tablet?",
    "The authors couldn't reproduce the earlier finding, although their methodology closely mirrored the original report.",
    "They're investigating whether CRISPR-based base editors introduce unintended off-target cytosine-to-thymine conversions.",
    "I've never observed such pronounced baseline variability in serum troponin I measurements across healthy volunteers.",
    "Who's responsible for auditing de-identified clinical trial registries and harmonizing adverse event MedDRA codes?",
    "Ain't no single biomarker sufficient for early pancreatic cancer screening in asymptomatic populations.",
    "You'd expect smaller confidence intervals once the multicenter registry accrues an additional ten thousand patients.",
    "We're calibrating the spectrometer's wavelength drift using argon emission standards every morning before acquisition.",
    "Could the observed effect simply reflect residual confounding, selection bias, or immortal time bias?",
    "Multiple linear regression adjusted for age, biological sex, body mass index, smoking status, and baseline HbA1c.",
]

EDGE_CASES = [
    "",
    " ",
    "x",
    "\n\t\r\n",
    "Aspirin inhibits platelet aggregation.",
    "We used BERT for named entity recognition on the CoNLL-2003 dataset.",
    "Dr. Smith's shouldn't've. 4 a.m. I can't go! isn't it?",
    "3.21e-7 µg ml−1 α, β, IL-2, C57BL/6, COVID‑19. EGFR+. 水 和 💧.",
    "0.05% (w/v)\n\n85±4.3 °C; Fig. S1[a]",
    "ℕ ABC 👩‍🔬 <NA> -LSB- -RRB- '' .",
    "zzzz-XQqz-UNSEEN####42",
    "Ala Gly lysine Glu. The P-value was P < 0.05.",
    " " * 50,
    "EGFR " * 120,
    "How can we assess NER on CoNLL-2003?",
    "We use a graph neural network for node classification on the Cora dataset.",
    "We evaluated BERT on the SQuAD dataset for question answering.",
    "Let's see if they're gonna win, ain't it got'ta be better? c'm on y' all!",
    "Nothin' and nuthin' changed when we ran the assay.",
    "Aspirin   inhibits\t\tplatelet\naggregation .",
]


def write_corpus(
    path: pathlib.Path,
    docs,
    tag_to_id: dict[str, int],
    pos_to_id: dict[str, int],
    morph_to_id: dict[str, int],
    dep_to_id: dict[str, int],
    include_refs: bool,
) -> dict:
    # Binary format SCILGC01:
    # [8B magic][u32 n_docs][u32 total_tokens][u32 has_refs][u32 reserved]
    # doc_offsets[n_docs + 1] (u32)
    # feats[total_tokens * 6] (u64): NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE
    # orths[total_tokens] (u64)
    # lowers[total_tokens] (u64)
    # row_ids[total_tokens] (i32)
    # flags[total_tokens] (u8): bit0=is_space
    # if has_refs:
    #   ref_tag[total_tokens] (i32)
    #   ref_pos[total_tokens] (i32)
    #   ref_morph[total_tokens] (i32)
    #   ref_head[total_tokens] (i32)  -- relative head offset (same as token.head - token.i)
    #   ref_dep[total_tokens] (i32)
    #   ref_sent_start[total_tokens] (i8)
    #   ref_ent_iob[total_tokens] (u8)  -- 0=unset,1=I,2=O,3=B
    #   ref_lemma_hash[total_tokens] (u64)
    #   ref_tensor[total_tokens * 96] (f32)
    n_docs = len(docs)
    offsets = np.zeros(n_docs + 1, dtype="<u4")
    total = 0
    for i, d in enumerate(docs):
        total += len(d)
        offsets[i + 1] = total

    feats = np.zeros((total, 6), dtype="<u8")
    orths = np.zeros(total, dtype="<u8")
    lowers = np.zeros(total, dtype="<u8")
    row_ids = np.full(total, -1, dtype="<i4")
    flags = np.zeros(total, dtype="<u1")

    ref_tag = np.zeros(total, dtype="<i4") if include_refs else None
    ref_pos = np.zeros(total, dtype="<i4") if include_refs else None
    ref_morph = np.zeros(total, dtype="<i4") if include_refs else None
    ref_head = np.zeros(total, dtype="<i4") if include_refs else None
    ref_dep = np.zeros(total, dtype="<i4") if include_refs else None
    ref_sent = np.zeros(total, dtype="<i1") if include_refs else None
    ref_iob = np.zeros(total, dtype="<u1") if include_refs else None
    ref_lemma = np.zeros(total, dtype="<u8") if include_refs else None
    ref_tensor = np.zeros((total, 96), dtype="<f4") if include_refs else None

    unique_orths = set()
    oov_count = 0
    pos_idx = 0
    for d in docs:
        n = len(d)
        if n == 0:
            continue
        arr = d.to_array([ORTH, NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE, LOWER, ID])
        orths[pos_idx : pos_idx + n] = arr[:, 0]
        feats[pos_idx : pos_idx + n, :] = arr[:, 1:7]
        lowers[pos_idx : pos_idx + n] = arr[:, 7]
        rid = arr[:, 8].view(np.uint64).astype(np.int64)
        # Missing sentinel is UINT64_MAX -> -1
        rid_i32 = np.where(arr[:, 8] == np.uint64(0xFFFFFFFFFFFFFFFF), -1, arr[:, 8].astype(np.int32))
        row_ids[pos_idx : pos_idx + n] = rid_i32
        flags[pos_idx : pos_idx + n] = arr[:, 6].astype(np.uint8)
        oov_count += int((rid_i32 < 0).sum())
        unique_orths.update(arr[:, 0].tolist())

        if include_refs:
            tens = d.tensor
            if tens.shape == (n, 96):
                ref_tensor[pos_idx : pos_idx + n, :] = tens
            for j, t in enumerate(d):
                k = pos_idx + j
                ref_tag[k] = tag_to_id.get(t.tag_, -1)
                ref_pos[k] = pos_to_id.get(t.pos_, 0)
                ms = str(t.morph)
                if ms == "_":
                    ms = ""
                ref_morph[k] = morph_to_id.get(ms, 0)
                ref_head[k] = t.head.i - t.i
                ref_dep[k] = dep_to_id.get(t.dep_, 0)
                ss = t.is_sent_start
                ref_sent[k] = 1 if ss is True else (-1 if ss is False else 0)
                ref_iob[k] = t.ent_iob
                ref_lemma[k] = t.lemma

        pos_idx += n

    with path.open("wb") as f:
        f.write(b"SCILGC01")
        f.write(struct.pack("<IIII", n_docs, total, 1 if include_refs else 0, 0))
        offsets.tofile(f)
        feats.tofile(f)
        orths.tofile(f)
        lowers.tofile(f)
        row_ids.tofile(f)
        flags.tofile(f)
        if include_refs:
            ref_tag.tofile(f)
            ref_pos.tofile(f)
            ref_morph.tofile(f)
            ref_head.tofile(f)
            ref_dep.tofile(f)
            ref_sent.tofile(f)
            ref_iob.tofile(f)
            ref_lemma.tofile(f)
            ref_tensor.tofile(f)

    return {
        "docs": n_docs,
        "tokens": total,
        "unique_types": len(unique_orths),
        "oov_tokens": oov_count,
        "bytes": path.stat().st_size,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-dir",
        default=None,
        help="Path to extracted en_core_sci_lg-0.5.4 directory (or set SCI_LG_MODEL_DIR)",
    )
    args = p.parse_args()
    model_root = resolve_model_dir(args.model_dir)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Load manifest from export_model.py to get exact label ID maps
    native_bin = DATA_DIR / "sci_lg_native.bin"
    raw = native_bin.read_bytes()
    assert raw[:8] == b"SCILGN01"
    json_len, _, _ = struct.unpack_from("<QQQ", raw, 8)
    manifest = json.loads(raw[64 : 64 + json_len].decode("utf-8"))

    tag_to_id = {s: i for i, s in enumerate(manifest["tag_labels"])}
    pos_to_id = {s: i for i, s in enumerate(manifest["pos_labels"])}
    morph_to_id = {s: i for i, s in enumerate(manifest["morph_labels"])}
    dep_to_id = {s: i for i, s in enumerate(manifest["dep_labels"])}

    print("Loading official en_core_sci_lg 0.5.4...")
    nlp = spacy.load(str(model_root))

    # Build random vocab words to boost lexical diversity > 3,000 unique types
    rng = random.Random(20261228)
    k2r_keys = list(nlp.vocab.vectors.key2row.keys())
    sampled_words = []
    for _ in range(20000):
        k = k2r_keys[rng.randrange(len(k2r_keys))]
        if k in nlp.vocab.strings:
            w = nlp.vocab.strings[k]
            if w and w.isascii() and w.isprintable() and " " not in w and "\n" not in w and "\t" not in w:
                sampled_words.append(w)
        if len(sampled_words) >= 2400:
            break

    # Parity corpus: edge cases + all 100 diverse scientific sentences + 75 random-vocab scientific sentences
    parity_texts = list(EDGE_CASES) + list(BASE_SENTENCES)
    for i in range(0, len(sampled_words), 24):
        chunk = sampled_words[i : i + 24]
        if len(chunk) >= 8:
            parity_texts.append(
                f"We analyzed {', '.join(chunk[:8])} and observed {chunk[8] if len(chunk)>8 else 'change'} "
                f"with {' '.join(chunk[9:16])} in the {' '.join(chunk[16:24])} cohort."
            )
    # Also add multi-sentence documents (2-4 sentences per doc) to test sentence splitting & deproj
    for i in range(0, len(BASE_SENTENCES), 3):
        parity_texts.append(" ".join(BASE_SENTENCES[i : i + 3]))

    print(f"Running official spaCy on {len(parity_texts)} parity docs...")
    parity_docs = list(nlp.pipe(parity_texts, batch_size=32))
    p_stats = write_corpus(
        DATA_DIR / "parity_corpus.bin",
        parity_docs,
        tag_to_id,
        pos_to_id,
        morph_to_id,
        dep_to_id,
        include_refs=True,
    )
    (DATA_DIR / "parity_texts.json").write_text(
        json.dumps(parity_texts, ensure_ascii=False), encoding="utf-8"
    )
    print("parity_corpus:", p_stats)

    # Also save exact entity spans & lemma strings for parity evaluation
    parity_meta = []
    for d in parity_docs:
        parity_meta.append(
            {
                "len": len(d),
                "ents": [(e.start, e.end, e.label_) for e in d.ents],
                "lemmas": [t.lemma_ for t in d],
            }
        )
    (DATA_DIR / "parity_meta.json").write_text(
        json.dumps(parity_meta, ensure_ascii=False), encoding="utf-8"
    )

    # Benchmark corpus: 2,048 multi-sentence scientific docs (~100k+ tokens, >3k unique types)
    bench_texts = []
    for i in range(2048):
        s1 = BASE_SENTENCES[i % len(BASE_SENTENCES)]
        s2 = BASE_SENTENCES[(i * 7 + 13) % len(BASE_SENTENCES)]
        if i % 4 == 0:
            w = sampled_words[(i * 3) % len(sampled_words)]
            w2 = sampled_words[(i * 5 + 17) % len(sampled_words)]
            s3 = f" Additional cohort {w} and {w2} yielded p={0.001*(1+(i%9)):.3f} (n={120+i%500})."
        else:
            s3 = ""
        bench_texts.append(f"{s1} {s2}{s3}")

    print(f"Tokenizing {len(bench_texts)} benchmark docs...")
    bench_docs = [nlp.make_doc(t) for t in bench_texts]
    b_stats = write_corpus(
        DATA_DIR / "bench_corpus.bin",
        bench_docs,
        tag_to_id,
        pos_to_id,
        morph_to_id,
        dep_to_id,
        include_refs=False,
    )
    (DATA_DIR / "bench_texts.json").write_text(
        json.dumps(bench_texts, ensure_ascii=False), encoding="utf-8"
    )
    print("bench_corpus:", b_stats)


if __name__ == "__main__":
    main()
