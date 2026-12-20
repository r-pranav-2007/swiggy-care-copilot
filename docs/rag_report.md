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
