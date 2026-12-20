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

<!-- BEGIN retrieval_eval -->
## Retrieval evaluation (12 labelled questions)

Methods: semantic retrieval on the section chunks; semantic retrieval on the fixed-size chunks (a chunk is correct if its [start, end) character range overlaps the correct policy's section, so a fixed chunk that also contains part of a neighbouring policy still counts); and a keyword baseline on the section chunks. The keyword score is the number of distinct query words found in the chunk after lowercasing, removing punctuation and removing scikit-learn English stop words (exact word match, no stemming). Ties are broken by policy order (P01 first), including the all-zero case.

| method                           | hit@1         | hit@3         |
|:---------------------------------|:--------------|:--------------|
| semantic, section chunks         | 10/12 (83.3%) | 11/12 (91.7%) |
| semantic, fixed-size chunks      | 10/12 (83.3%) | 11/12 (91.7%) |
| keyword baseline, section chunks | 5/12 (41.7%)  | 8/12 (66.7%)  |

### Every question, top-1 result of each method

Cells show the top-1 chunk, its score (cosine similarity, or number of matched query words for the keyword baseline) and whether it is correct.

| #   | question                                                              | correct   | semantic (section) top-1   | semantic (fixed) top-1   | keyword top-1   |
|:----|:----------------------------------------------------------------------|:----------|:---------------------------|:-------------------------|:----------------|
| 1   | My food reached after an hour, do I get anything for the wait?        | P01       | P04 0.446 miss             | F04 0.410 miss           | P04 2 miss      |
| 2   | How long until the money is back in my bank account after cancelling? | P02       | P02 0.534 hit              | F02 0.482 hit            | P05 1 miss      |
| 3   | They forgot to include my raita                                       | P03       | P03 0.308 hit              | F03 0.274 hit            | P01 0 miss      |
| 4   | The biryani was stone cold and soggy when it arrived                  | P04       | P04 0.276 hit              | F04 0.249 hit            | P04 1 hit       |
| 5   | Amount debited from my UPI but the order did not go through           | P05       | P05 0.519 hit              | F05 0.471 hit            | P02 2 miss      |
| 6   | Can I pay by cash for a 3000 rupee order?                             | P06       | P06 0.551 hit              | F07 0.499 hit            | P01 1 miss      |
| 7   | I changed my mind right after placing the order, any charge?          | P07       | P07 0.409 hit              | F08 0.478 hit            | P07 3 hit       |
| 8   | Can I use two coupons together?                                       | P08       | P08 0.425 hit              | F09 0.380 hit            | P01 0 miss      |
| 9   | I got a new SIM and need to update my registered number               | P09       | P09 0.491 hit              | F10 0.365 hit            | P09 2 hit       |
| 10  | The app freezes whenever I open the cart                              | P10       | P10 0.531 hit              | F12 0.411 hit            | P10 1 hit       |
| 11  | Do Gold members pay delivery fee on small orders?                     | P11       | P11 0.662 hit              | F07 0.484 miss           | P11 4 hit       |
| 12  | Nobody solved my issue for three days, who do I talk to?              | P12       | P03 0.332 miss             | F14 0.304 hit            | P02 1 miss      |

### Where keyword search fails and semantic (section) retrieval succeeds (hit@1)

| #   | question                                                              | correct   | keyword top-1   | vocabulary gap                                                                                                |
|:----|:----------------------------------------------------------------------|:----------|:----------------|:--------------------------------------------------------------------------------------------------------------|
| 2   | How long until the money is back in my bank account after cancelling? | P02       | P05             | "money ... back in my bank account" vs the policy's "refunds go back to the original payment method"          |
| 3   | They forgot to include my raita                                       | P03       | P01             | "forgot to include my raita" vs "missing or incorrect item" (no shared word at all)                           |
| 5   | Amount debited from my UPI but the order did not go through           | P05       | P02             | "debited ... did not go through" vs "deducted ... not confirmed"                                              |
| 6   | Can I pay by cash for a 3000 rupee order?                             | P06       | P01             | "3000 rupee" vs "2000 INR", and "order" vs "Orders" (plural), so only "cash" matched and six chunks tied at 1 |
| 8   | Can I use two coupons together?                                       | P08       | P01             | "two coupons together" vs "one promo code ... not combinable" (no shared word at all)                         |

### Where semantic (section) retrieval misses at hit@1

| #   | question                                                       | correct   | semantic top-1   | correct policy in top 3   | likely reason                                                                                                                                                                                                                                                           |
|:----|:---------------------------------------------------------------|:----------|:-----------------|:--------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1   | My food reached after an hour, do I get anything for the wait? | P01       | P04              | yes                       | "food reached after an hour" overlaps P04's "food ... within 1 hour of delivery", while P01 states its limits in minutes ("30 minutes or more after the promised ETA") and never mentions food; the correct policy is still second (hit@3).                             |
| 12  | Nobody solved my issue for three days, who do I talk to?       | P12       | P03              | no                        | "three days ... who do I talk to" has no counterpart in P12, which says "48 hours" and "senior care executive"; the days-vs-hours unit mismatch and the generic complaint wording let P03 (care handling a reported problem) score higher, and P12 is not in the top 3. |
<!-- END retrieval_eval -->

<!-- BEGIN prompt_llm -->
## Prompt builder and mock LLM

build_prompt(query, chunks, history=None, sufficient=True) returns one string with the labelled sections Goal, Context, Constraint, Format, Example and Question, in that order. The static sections (Goal, Constraint, Format, Example) live in prompts/system_prompt.md and are read from there. Each context chunk is one line prefixed with its source tag ([P05], or [MEMORY]); a newline inside a chunk is shown as " | ". When the context is insufficient the Context section is exactly "CONTEXT: INSUFFICIENT". History, if given, follows the chunks under "Conversation so far:".

mock_llm(prompt) is plain deterministic Python with no network access. It answers only from the first context line (heading removed, first two sentences, under 80 words) and ends with that line's tag; for an insufficient context it returns exactly "No policy found for this question.". Calling it twice on the same prompt gave identical output (asserted).

### One full prompt (question: "Amount debited from my UPI but the order did not go through")

```
## Goal
You are the Swiggy Care assistant. Answer the customer's question using only the policy text or the remembered facts given in the Context section.

## Context
[P05] ## P05 - Failed Payments with Amount Deducted | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.
[P06] ## P06 - Cash on Delivery Rules | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.
[P07] ## P07 - Order Cancellation | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.

## Constraint
- Answer only from the Context; do not use outside knowledge and do not invent rules, amounts or time limits.
- Cite the source tag of the context line you used: the policy ID (for example P05) or MEMORY.
- If the Context does not contain the answer, say so plainly with exactly: No policy found for this question.
- Keep the answer under 80 words.

## Format
Reply with exactly this layout and nothing else:
<answer sentence(s)> [<TAG>]
where <TAG> is the policy ID (for example P05) or MEMORY of the context line used.

## Example
Example 1 (answers with a citation)
Context: [P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.
Question: My money was debited but the order failed, what happens?
Answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]

Example 2 (refuses because no policy applies)
Context: CONTEXT: INSUFFICIENT
Question: What is the capital of Australia?
Answer: No policy found for this question.

## Question
Amount debited from my UPI but the order did not go through
```

mock_llm output:

```
If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]
```

With sufficient=False the same question returns exactly: No policy found for this question.
<!-- END prompt_llm -->

<!-- BEGIN hallucination -->
## Hallucination check

answer(query) retrieves the top 3 chunks, marks the context sufficient only if the top-1 cosine score is at least MIN_SCORE, builds the prompt and calls mock_llm. All 12 in-scope questions and 3 out-of-scope questions were run.

| type         | query                                                                 | top-1 policy   | score   | sufficient   | answer                                                                                                                                                                                                                                        | correct?           |
|:-------------|:----------------------------------------------------------------------|:---------------|:--------|:-------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------|
| in-scope #1  | My food reached after an hour, do I get anything for the wait?        | P04            | 0.4460  | yes          | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]       | no (expected P01)  |
| in-scope #2  | How long until the money is back in my bank account after cancelling? | P02            | 0.5340  | yes          | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]                                                                 | yes (expected P02) |
| in-scope #3  | They forgot to include my raita                                       | P03            | 0.3080  | yes          | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                      | yes (expected P03) |
| in-scope #4  | The biryani was stone cold and soggy when it arrived                  | P04            | 0.2763  | yes          | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]       | yes (expected P04) |
| in-scope #5  | Amount debited from my UPI but the order did not go through           | P05            | 0.5190  | yes          | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]            | yes (expected P05) |
| in-scope #6  | Can I pay by cash for a 3000 rupee order?                             | P06            | 0.5507  | yes          | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. [P06]                                                                                                                                | yes (expected P06) |
| in-scope #7  | I changed my mind right after placing the order, any charge?          | P07            | 0.4088  | yes          | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07]                                                    | yes (expected P07) |
| in-scope #8  | Can I use two coupons together?                                       | P08            | 0.4246  | yes          | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08]                                                                                                                        | yes (expected P08) |
| in-scope #9  | I got a new SIM and need to update my registered number               | P09            | 0.4905  | yes          | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | yes (expected P09) |
| in-scope #10 | The app freezes whenever I open the cart                              | P10            | 0.5306  | yes          | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                 | yes (expected P10) |
| in-scope #11 | Do Gold members pay delivery fee on small orders?                     | P11            | 0.6623  | yes          | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                            | yes (expected P11) |
| in-scope #12 | Nobody solved my issue for three days, who do I talk to?              | P03            | 0.3322  | yes          | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                      | no (expected P12)  |
| out-of-scope | What is the capital of Australia?                                     | P11            | 0.0207  | no           | No policy found for this question.                                                                                                                                                                                                            | yes (refused)      |
| out-of-scope | Recommend a good laptop under 60000 rupees                            | P10            | 0.1381  | no           | No policy found for this question.                                                                                                                                                                                                            | yes (refused)      |
| out-of-scope | How do I invest in mutual funds?                                      | P02            | 0.0462  | no           | No policy found for this question.                                                                                                                                                                                                            | yes (refused)      |

### MIN_SCORE and the evidence for it

| group            | lowest top-1   | highest top-1   |
|:-----------------|:---------------|:----------------|
| in-scope (12)    | 0.2763         | 0.6623          |
| out-of-scope (3) | 0.0207         | 0.1381          |

Rule: the two groups separate (highest out-of-scope top-1 0.1381 < lowest in-scope top-1 0.2763), so MIN_SCORE is their midpoint 0.2072 rounded to 2 decimals. **MIN_SCORE = 0.21** (stored in src/rag.py).

Limitation: MIN_SCORE was tuned on these same 15 queries, so the clean separation is not evidence that it will hold on new questions; with only 3 out-of-scope examples the margin is thin evidence.

### Results

- In-scope questions whose answer cites the correct policy ID: 10 of 12.
- In-scope questions wrongly refused by MIN_SCORE: 0 of 12.
- Out-of-scope questions answered with exactly "No policy found for this question.": 3 of 3 (asserted).
- The 2 remaining in-scope answers are confident but cite the wrong policy: the threshold cannot catch retrieval errors where the top-1 score is high, only out-of-scope questions with low scores.
<!-- END hallucination -->

<!-- BEGIN rag_vs_finetuning -->
## RAG versus fine-tuning

1. The care handbook changes often: for example P01 sets late-delivery credits at 30 and 60 minutes, and those limits can be revised at any time.
2. With retrieval, editing data/raw/policies.md and re-running src.rag re-embeds all 12 policy chunks, and the next answer reflects the change immediately.
3. Every retrieval answer ends with the policy ID it came from, so a reader can check it against the handbook; a fine-tuned model has the text spread across its weights and cannot point to a source.
4. Retraining or fine-tuning is slow, needs labelled question-and-answer examples for each change, and keeps serving the old limits until it is retrained, which is a risk for amounts customers rely on.
5. Retrieval is not perfect (top-1 was correct for 10 of 12 labelled questions), but a wrong answer is visible with its citation and is fixed by editing text, not by retraining.
6. A trained model is the better tool for ticket routing (Part C): the label set is fixed (six categories) and the MiniLM embeddings + PyTorch MLP learned it from 720 labelled training tickets, reaching a test macro-F1 of 0.9778, and there is no document to quote for it.
7. Refund-risk scoring (Part B) is the same kind of task: a numeric prediction learned from many labelled orders, which no policy paragraph can answer.
<!-- END rag_vs_finetuning -->
