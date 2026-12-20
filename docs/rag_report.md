# RAG Report

<!-- BEGIN chunking -->
## Chunking

Handbook length: 2976 characters (newline-normalised text of data/raw/policies.md).

| chunker                                 |   chunks |
|:----------------------------------------|---------:|
| section (one per policy)                |       12 |
| fixed-size (200 characters, no overlap) |       15 |

Of the 15 fixed-size chunks, 11 start or end in the middle of a word (a letter or digit on both sides of the cut), and 11 contain text from more than one policy section. Three real examples:

F01 (chars 200-400; ends mid-word; overlaps P01, P02)

```
 more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.

## P02 - Refund Timelines
Approved refunds go back to the original paym
```

F02 (chars 400-600; starts and ends mid-word; overlaps P02)

```
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
```

F03 (chars 600-800; starts mid-word; overlaps P02, P03)

```
aced.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery
```

A cut in the middle of a word leaves fragments such as half a number or half a keyword, which an embedding model cannot read as the original term. Because the slices ignore policy boundaries, a chunk can also hold the end of one policy and the start of the next, mixing two rules in one vector, and a policy's amount can end up in a different chunk from the condition it belongs to.
<!-- END chunking -->

<!-- BEGIN embeddings_store -->
## Embeddings, cosine similarity and the policy store

Model: all-MiniLM-L6-v2 (reused from src/text.py, get_embedder/embed).

| chunk set         | matrix shape   |
|:------------------|:---------------|
| section chunks    | (12, 384)      |
| fixed-size chunks | (15, 384)      |

Both matrices have 384 columns (asserted).

cosine_sim(a, b) = dot(a, b) / (norm(a) x norm(b)), implemented with numpy. It was compared with sklearn.metrics.pairwise.cosine_similarity on 30 random vector pairs (seed 42) drawn from all 27 chunk vectors. Largest absolute difference: 1.067e-07 (asserted < 1e-6).

### Stores

- data/processed/policy_store.json: 12 section chunks, each with chunk_id, policy_id, text and vector.
- data/processed/policy_store_fixed.json: 15 fixed-size chunks, each with chunk_id, start, end, text and vector.

retrieve(query, k=3, store=None) embeds the query with the same model, scores every chunk with cosine_sim and returns the top k as {chunk_id, policy_id, text, score}, sorted by descending score (the sorting is asserted on a test query). With store=None it uses the section store, loaded once and cached.
<!-- END embeddings_store -->
