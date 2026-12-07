# TRACE Prompt

This document presents the prompt used by the original TRACE context-repair configuration: **Structured Verified Facts + Atomic Search Query**.

Text enclosed in square brackets describes content inserted at runtime and is not literal prompt text, except for the generated labels `[Verified fact N]` and `[Doc N]`: their brackets are part of the actual prompt and `N` is replaced by an integer. Angle-bracketed fields, such as `<atomic question>`, are literal output-format instructions shown to the model.

## State Reader Prompt

The state reader decomposes the original multi-hop question, identifies evidence-supported atomic facts, and generates retrieval queries for missing evidence. The same prompt is called in every repair round. Verified facts produced in earlier rounds are supplied as memory in later rounds.

### System message

```text
You help with multi-hop question answering by decomposing the original question into atomic questions and answering only the atomic questions supported by the provided evidence. Use only the current documents and verified facts. Do not use outside knowledge.
```

### User message

```text
Question:
[Original question]

Verified facts from previous rounds:
[In the first round, insert "None". In later rounds, insert every previously verified fact using the following repeated block:]

[Verified fact N]
Atomic question: [Atomic question associated with the verified fact]
Answer: [Evidence-supported answer]
Evidence: [Evidence reference]
Reasoning: [Explanation of how the evidence supports the answer]

Current retrieved documents:
[Insert every current retrieved document using the following repeated block:]

[Doc N]
Wikipedia Title: [Title and text of retrieved document N]

Task:
Break the original question into atomic questions that are useful for answering it.
For each atomic question, answer it only if the current documents and verified facts support an answer.
If not supported, mark it Unknown.

Use this format for each atomic question:

Atomic question: <atomic question>
Evidence: Doc <N>, "<exact quote copied from one current document>"
Reasoning: <explain how the evidence supports the answer>
Answer: <answer based only on the evidence>
Confidence: <number from 0.00 to 1.00>

If a verified fact supports the answer, use:
Evidence: Verified fact <N>

If no current document or verified fact supports the answer, use:
Evidence: None
Reasoning: The available evidence does not answer this atomic question.
Answer: Unknown
Confidence: 0.00

After the atomic questions, list only the missing information that still needs retrieval.
Use this format:

Needed atomic question: <question that still needs evidence>
Search query: <short entity-focused query>

If no more retrieval is needed, write:
No further search needed.

Rules:
- Do not output JSON.
- Do not output used_doc_ids or global state.
- Do not number the atomic-question blocks.
- Evidence quotes from documents must be copied exactly from one of Doc 1 through Doc [number of current retrieved documents].
- If a quote is only related but does not answer the atomic question, answer Unknown.
- Use verified facts to instantiate entities in later atomic questions.
- Generate at most [maximum number of next-hop queries] search queries total.
```

## Final Question Answering Prompt

After TRACE finishes context repair, the final selected documents are passed to the `rag_qa_musique` prompt. This is one model call containing the following four messages.

### Message 1 — System

```text
As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. Your response start after "Thought: ", where you will methodically break down the reasoning process, illustrating how you arrive at conclusions. Conclude with "Answer: " to present a concise, definitive response, devoid of additional elaborations.
```

### Message 2 — User (one-shot example)

```text
Wikipedia Title: The Last Horse
The Last Horse (Spanish:El último caballo) is a 1950 Spanish comedy film directed by Edgar Neville starring Fernando Fernán Gómez.
Wikipedia Title: Southampton
The University of Southampton, which was founded in 1862 and received its Royal Charter as a university in 1952, has over 22,000 students. The university is ranked in the top 100 research universities in the world in the Academic Ranking of World Universities 2010. In 2010, the THES - QS World University Rankings positioned the University of Southampton in the top 80 universities in the world. The university considers itself one of the top 5 research universities in the UK. The university has a global reputation for research into engineering sciences, oceanography, chemistry, cancer sciences, sound and vibration research, computer science and electronics, optoelectronics and textile conservation at the Textile Conservation Centre (which is due to close in October 2009.) It is also home to the National Oceanography Centre, Southampton (NOCS), the focus of Natural Environment Research Council-funded marine research.
Wikipedia Title: Stanton Township, Champaign County, Illinois
Stanton Township is a township in Champaign County, Illinois, USA. As of the 2010 census, its population was 505 and it contained 202 housing units.
Wikipedia Title: Neville A. Stanton
Neville A. Stanton is a British Professor of Human Factors and Ergonomics at the University of Southampton. Prof Stanton is a Chartered Engineer (C.Eng), Chartered Psychologist (C.Psychol) and Chartered Ergonomist (C.ErgHF). He has written and edited over a forty books and over three hundered peer-reviewed journal papers on applications of the subject. Stanton is a Fellow of the British Psychological Society, a Fellow of The Institute of Ergonomics and Human Factors and a member of the Institution of Engineering and Technology. He has been published in academic journals including "Nature". He has also helped organisations design new human-machine interfaces, such as the Adaptive Cruise Control system for Jaguar Cars.
Wikipedia Title: Finding Nemo
Finding Nemo Theatrical release poster Directed by Andrew Stanton Produced by Graham Walters Screenplay by Andrew Stanton Bob Peterson David Reynolds Story by Andrew Stanton Starring Albert Brooks Ellen DeGeneres Alexander Gould Willem Dafoe Music by Thomas Newman Cinematography Sharon Calahan Jeremy Lasky Edited by David Ian Salter Production company Walt Disney Pictures Pixar Animation Studios Distributed by Buena Vista Pictures Distribution Release date May 30, 2003 (2003 - 05 - 30) Running time 100 minutes Country United States Language English Budget $$94 million Box office $$940.3 million

Question: When was Neville A. Stanton's employer founded?
Thought: 
```

### Message 3 — Assistant (one-shot example)

```text
The employer of Neville A. Stanton is University of Southampton. The University of Southampton was founded in 1862. 
Answer: 1862.
```

### Message 4 — User (current question)

```text
Wikipedia Title: [Title and text of final retrieved document 1]

Wikipedia Title: [Title and text of final retrieved document 2]

[Repeat the document block for all final documents supplied to QA.]

Question: [Original question]
Thought: 
```

The answer parser takes the text following the first `Answer:` marker as the final prediction.

## Runtime fields

| Field | Meaning |
|---|---|
| `[Original question]` | The multi-hop question being answered. |
| `[Verified fact N]` | The identifier assigned to the N-th fact verified in an earlier repair round. |
| `[Evidence reference]` | A document quotation reference or `Verified fact N`. |
| `[Doc N]` | The identifier assigned to the N-th document in the current context. |
| `[Title and text of retrieved document N]` | The complete document string supplied to the state reader. |
| `[number of current retrieved documents]` | The number of documents included in the current state-reader call. |
| `[maximum number of next-hop queries]` | The configured value of `trace_max_next_hop_queries`. |
| `[Title and text of final retrieved document N]` | The N-th document selected by TRACE and passed to final QA, up to `qa_top_k`. |

## Source

The state reader prompt is implemented in `src/trace_rag/core/trace_context_repair.py` by `_state_reader_messages` and is logged under the stage name `trace_context_repair_state_reader`.

The final QA prompt is implemented in `src/trace_rag/prompts/templates/rag_qa_musique.py`. Its runtime user message is assembled in `src/trace_rag/bm25_rag.py::qa` (and equivalently in `src/trace_rag/dense_rag.py::qa`) and is logged under the stage name `qa`.
