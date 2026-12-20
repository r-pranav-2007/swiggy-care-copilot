# Agent Report

<!-- BEGIN rules -->
## Rule table

Rules are tried in order; the first match wins. The ticket category from classify_ticket is recorded in Perceive but only the rules below choose the tools.

| Rule | Condition | Tools called | Outcome |
|:--|:--|:--|:--|
| R0 | Empty or whitespace-only message | none | Polite refusal asking for a message |
| R1 | A token ORD<digits> that is not exactly ORD + 6 digits | none | Polite refusal naming the bad order ID |
| R2 | A well-formed order ID in the message | get_order_details | If it returns an error (not found): polite refusal, no other tool |
| R3 | R2 found the order (any ticket category) | check_delay_compensation, predict_refund_risk | Compensation answer from P01 using the tool results |
| R4 | No ID in the message, the session remembers last_order_id, and the message is about lateness or compensation (late, delay, compensat, wait, credit, get anything) | get_order_details, check_delay_compensation (on the remembered ID) | Compensation answer from P01 |
| R5 | Memory question (remind, my name, which order, what did I ask, earlier) | none | Answer from key facts, or from vector recall for what-did-I-ask questions, tagged MEMORY |
| R6 | Introduction only (name or city found, no question) | none | Acknowledge, tagged MEMORY |
| R7 | Anything else (policy question) | search_policy | Answer from the retrieved policy chunk, or refuse if top-1 score < MIN_SCORE |
<!-- END rules -->
