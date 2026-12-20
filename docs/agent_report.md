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

<!-- BEGIN session -->
## Scripted 12-turn session

One Memory session, turns run in order. "Buffer tokens" is the size of the buffer view put in that turn's prompt (whitespace-separated words, user and AI turns counted; limit 150); "dropped" says whether older turns were left out of that view.

| turn   | user                                                          | answer                                                                                                                                                                                                                                        | rule   | tools called                                                     | buffer tokens   | dropped   | recalled turns                |
|:-------|:--------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------|:-----------------------------------------------------------------|:----------------|:----------|:------------------------------|
| 1      | Hi, I am Aarav from Pune.                                     | Hello Aarav, nice to meet you. I have noted that you are from Pune. [MEMORY]                                                                                                                                                                  | R6     | none                                                             | 0               | no        | -                             |
| 2      | My order ORD000266 was very late.                             | Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134 min), so under policy P01 you get a 100 INR wallet credit, added automatically within 24 hours. [P01]                                                    | R3     | get_order_details, check_delay_compensation, predict_refund_risk | 23              | no        | turn 1 (0.15)                 |
| 3      | Will I get any compensation for it?                           | Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134 min), so under policy P01 you get a 100 INR wallet credit, added automatically within 24 hours. [P01]                                                    | R4     | get_order_details, check_delay_compensation                      | 62              | no        | turn 2 (0.11); turn 1 (0.05)  |
| 4      | Also what is the refund timeline for UPI?                     | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]                                                                 | R7     | search_policy                                                    | 102             | no        | turn 2 (0.27); turn 3 (0.22)  |
| 5      | Can I use two promo codes next time?                          | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08]                                                                                                                        | R7     | search_policy                                                    | 143             | no        | turn 2 (0.24); turn 3 (0.15)  |
| 6      | How do I change my registered mobile number?                  | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | R7     | search_policy                                                    | 149             | yes       | turn 5 (0.22); turn 2 (0.13)  |
| 7      | Do Gold members get free delivery?                            | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                            | R7     | search_policy                                                    | 146             | yes       | turn 2 (0.19); turn 3 (0.19)  |
| 8      | The app freezes on the cart page.                             | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                 | R7     | search_policy                                                    | 145             | yes       | turn 2 (0.19); turn 7 (0.13)  |
| 9      | What is the cancellation fee after the restaurant accepts?    | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07]                                                    | R7     | search_policy                                                    | 147             | yes       | turn 4 (0.32); turn 7 (0.31)  |
| 10     | Is Cash on Delivery allowed for a 2500 rupee order?           | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. [P06]                                                                                                                                | R7     | search_policy                                                    | 127             | yes       | turn 7 (0.42); turn 9 (0.23)  |
| 11     | Remind me which order I complained about and what is my name? | From what you told me, your name is Aarav and the order you mentioned last is ORD000266. [MEMORY]                                                                                                                                             | R5     | none                                                             | 120             | yes       | turn 2 (0.49); turn 3 (0.19)  |
| 12     | What did I ask earlier about changing my number?              | In turn 6 you asked: 'How do I change my registered mobile number?' (similarity 0.56). [MEMORY]                                                                                                                                               | R5     | none                                                             | 144             | yes       | turn 6 (0.56); turn 11 (0.31) |

The buffer view never exceeded 150 tokens (maximum 149). Older turns were first dropped from the view at turn 6. The full buffer (24 entries), the vector memory (12 user turns) and the key facts ({'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}) were never trimmed.

### Which memory component supplied each answer

| turn   | question                                                      | component                            | evidence                                                                                                                                        |
|:-------|:--------------------------------------------------------------|:-------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------|
| 3      | Will I get any compensation for it?                           | key facts: last_order_id (ORD000266) | rule R4; no order ID in the message, so the remembered one was used                                                                             |
| 11     | Remind me which order I complained about and what is my name? | key facts: name + last_order_id      | rule R5; no tool called; answered after older turns were dropped from the buffer view (dropped = yes), so the buffer could not have supplied it |
| 12     | What did I ask earlier about changing my number?              | vector memory recall                 | rule R5; top recalled turn 6 with similarity 0.5552                                                                                             |

Turn 12 recalled turn 6 ("How do I change my registered mobile number?") with cosine similarity 0.5552. Turns 4 to 10 cite P02, P08, P09, P11, P10, P07, P06 respectively (asserted).
<!-- END session -->
