# Data provenance

## Scope

This directory contains the prepared evaluation inputs used by TRACE. Each
question file contains 1,000 examples. The corresponding `*_corpus.json` file
contains the corpus material referenced by that prepared evaluation set:

| Dataset | Question file | Questions | Corpus file | Corpus records |
|---|---|---:|---|---:|
| MuSiQue | `musique.json` | 1,000 | `musique_corpus.json` | 11,656 |
| HotpotQA | `hotpotqa.json` | 1,000 | `hotpotqa_corpus.json` | 9,811 |
| 2WikiMultiHopQA | `2wikimultihopqa.json` | 1,000 | `2wikimultihopqa_corpus.json` | 6,119 |

These are processed research artifacts, not new datasets created by TRACE and
not complete copies of every upstream release. They follow the JSON schema used
by the HippoRAG evaluation distribution. The material was selected/formatted
upstream and packaged here without semantic edits for exact experiment
reproduction. Corpus records are flattened into the document representation
consumed by the runner.

## Sources and attribution

- MuSiQue: Trivedi et al., 2022, *MuSiQue: Multihop Questions via Single-hop Question Composition*.
- HotpotQA: Yang et al., 2018, *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*.
- 2WikiMultiHopQA: Ho et al., 2020, *Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps*.
- Prepared-data reference: [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG),
  commit `191f281122e2437743daf1dd2dae23059a14c088`
  (2025-02-27, “Introducing HippoRAG 2”), directory
  [`reproduce/dataset/`](https://github.com/OSU-NLP-Group/HippoRAG/tree/191f281122e2437743daf1dd2dae23059a14c088/reproduce/dataset).

### Verification performed on 2026-12-07

The six local files were compared against the Git blobs at the reference
commit available in the enclosing repository's history. Both raw file bytes
and parsed JSON values were compared:

| Files | Byte comparison | Parsed JSON comparison |
|---|---|---|
| `musique.json`, `musique_corpus.json` | Identical | Identical |
| `hotpotqa.json`, `hotpotqa_corpus.json` | Different serialization | Identical |
| `2wikimultihopqa.json`, `2wikimultihopqa_corpus.json` | Different serialization | Identical |

Parsed equality includes all records, fields, values, and list ordering.
No semantic data changes were found relative to this prepared-data reference.
This establishes a matching source revision; it does not independently establish
the original download date or the preprocessing history before that revision.

The complete prepared files used by TRACE are included in this directory. No
external repository or download is required to obtain the experiment data.

If the files are refreshed after review, record the source revision and
regenerate `SHA256SUMS`; do not silently replace them.

## Integrity

Run from the repository root:

```bash
(cd reproduce/dataset && sha256sum --check SHA256SUMS)
```

`SHA256SUMS` is the authoritative manifest for the six experiment artifacts.

## Terms

Official source declarations checked on 2026-12-07:

- MuSiQue: [the official repository's Data section](https://github.com/StonyBrookNLP/musique#data)
  states CC BY 4.0.
- HotpotQA: [the official website](https://hotpotqa.github.io/)
  states CC BY-SA 4.0 for both the dataset and its processed Wikipedia corpus.
- 2WikiMultiHopQA: [the official repository](https://github.com/Alab-NII/2wikimultihop)
  provides an Apache 2.0 license. This check confirms the repository declaration;
  supplementary terms inside the original downloadable data archives were not
  independently inspected.

License texts are in `licenses/`. Redistribution must preserve attribution,
notices, modification statements, and the HotpotQA share-alike terms.

## Citations

Please cite the original dataset papers and HippoRAG when using these files.
