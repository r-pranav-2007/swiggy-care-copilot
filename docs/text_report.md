# Text Report

<!-- BEGIN cleaning -->
## Text cleaning

clean_text lowercases first, then removes web addresses, order references (order #ORD...), mentions and hashtags with regular expressions (order references before generic hashtags), then removes punctuation and digits and splits into tokens. preprocess then removes scikit-learn English stop words and applies Porter stemming (NLTK).

Check: all 900 tickets were cleaned and preprocessed; no token contains a digit, punctuation, "http", "www", "@", "#" or "ord" followed by digits.

### Five tickets before and after cleaning

| feature             | ticket_id   | original                                                                                                           | clean_text                                                                                      | preprocess (stop words removed + stemmed)          |
|:--------------------|:------------|:-------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|:---------------------------------------------------|
| web address         | T0261       | incomplete order delivered, the raita is absent https://help.example.com/t/6474                                    | incomplete order delivered the raita is absent                                                  | incomplet order deliv raita absent                 |
| mention and hashtag | T0814       | kyc verification is stuck and I cannot continue @support #worstservice                                             | kyc verification is stuck and i cannot continue                                                 | kyc verif stuck continu                            |
| order reference     | T0542       | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help               |
| ALL CAPS            | T0161       | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                                                | got paneer instead of chicken wrong item delivered this is urgent                               | got paneer instead chicken wrong item deliv urgent |
| ends with !!!       | T0545       | I was promised a refund but nothing has come back to my account, very disappointed!!!                              | i was promised a refund but nothing has come back to my account very disappointed               | promis refund come account disappoint              |

### Stemming versus lemmatization (three words from this corpus)

The three most frequent corpus words (after stop-word removal) where Porter stemming and WordNet lemmatization (verb form first, noun otherwise) give different results:

| word     | corpus_count   | porter_stem   | wordnet_lemma   |
|:---------|:---------------|:--------------|:----------------|
| received | 86             | receiv        | receive         |
| solution | 83             | solut         | solution        |
| delivery | 83             | deliveri      | delivery        |

We chose stemming. For a routing classifier the output only has to be a consistent feature, not a readable word: stemming is fast, needs no part-of-speech tagging and no dictionary, and it merges inflected forms into one feature (here deliver -> deliv, delivered -> deliv, delivering -> deliv, but delivery -> deliveri, so related forms are merged only where Porter's rules allow it).
<!-- END cleaning -->

<!-- BEGIN bow_tfidf -->
## Bag of Words and TF-IDF

Both vectorisers use analyzer=preprocess over all 900 tickets (stop words removed, Porter-stemmed).

Vocabulary size: 170 terms.

| matrix                         | shape      | zero_cells_pct   |
|:-------------------------------|:-----------|:-----------------|
| Bag of Words (CountVectorizer) | (900, 170) | 96.13            |
| TF-IDF (TfidfVectorizer)       | (900, 170) | 96.13            |

### Manual TF-IDF (tfidf_manual)

tfidf_manual(corpus, doc_index, term): tf = count of the term / total terms in the document; idf = ln(total documents / documents containing the term).

Ticket T0545 (category refund_status): "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Preprocessed tokens: promis refund come account disappoint

Term: "refund"

| step                               | value    |
|:-----------------------------------|:---------|
| count of term in document          | 1        |
| total terms in document            | 5        |
| tf = count / total                 | 0.200000 |
| N (documents)                      | 900      |
| df (documents containing the term) | 129      |
| idf = ln(N / df)                   | 1.942582 |
| tf x idf                           | 0.388516 |
| tfidf_manual output                | 0.388516 |

The product 0.388516 equals the function output (asserted to within 1e-6).

Five highest-scoring terms of this ticket under tfidf_manual:

| term       | tfidf_manual   |
|:-----------|:---------------|
| come       | 0.716704       |
| promis     | 0.562682       |
| account    | 0.522548       |
| disappoint | 0.507943       |
| refund     | 0.388516       |

scikit-learn's TfidfVectorizer uses a smoothed idf, ln((1 + N) / (1 + df)) + 1, and L2-normalises each row, so its values differ from tfidf_manual by design.
<!-- END bow_tfidf -->

<!-- BEGIN class_balance -->
## Class balance

| category              |   tickets |
|:----------------------|----------:|
| app_or_account        |       150 |
| food_quality          |       150 |
| late_delivery         |       150 |
| payment_failure       |       150 |
| refund_status         |       150 |
| wrong_or_missing_item |       150 |

Total tickets: 900; the classes are perfectly balanced (150 to 150 per category).
<!-- END class_balance -->
