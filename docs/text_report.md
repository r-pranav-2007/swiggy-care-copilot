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

<!-- BEGIN classifier1 -->
## Classifier 1: TF-IDF + logistic regression

80/20 split, random_state=42, stratified on category: 720 train and 180 test tickets (30 per category in the test part). The split is saved in data/processed/ticket_split.csv so Classifier 2 uses the same split. Pipeline: TfidfVectorizer(analyzer=preprocess) + LogisticRegression(max_iter=2000, random_state=42); the vectoriser is fitted on the training tickets only.

### Per-class metrics on the test set

| category              |   precision |   recall |     f1 |   support |
|:----------------------|------------:|---------:|-------:|----------:|
| app_or_account        |      0.9032 |   0.9333 | 0.918  |        30 |
| food_quality          |      1      |   0.9333 | 0.9655 |        30 |
| late_delivery         |      0.9355 |   0.9667 | 0.9508 |        30 |
| payment_failure       |      0.9375 |   1      | 0.9677 |        30 |
| refund_status         |      1      |   0.9    | 0.9474 |        30 |
| wrong_or_missing_item |      0.9355 |   0.9667 | 0.9508 |        30 |

Macro-F1: 0.9500.

### Confusion matrix (rows actual, columns predicted)

|                              |   pred app_or_account |   pred food_quality |   pred late_delivery |   pred payment_failure |   pred refund_status |   pred wrong_or_missing_item |
|:-----------------------------|----------------------:|--------------------:|---------------------:|-----------------------:|---------------------:|-----------------------------:|
| actual app_or_account        |                    28 |                   0 |                    1 |                      1 |                    0 |                            0 |
| actual food_quality          |                     1 |                  28 |                    0 |                      0 |                    0 |                            1 |
| actual late_delivery         |                     1 |                   0 |                   29 |                      0 |                    0 |                            0 |
| actual payment_failure       |                     0 |                   0 |                    0 |                     30 |                    0 |                            0 |
| actual refund_status         |                     1 |                   0 |                    0 |                      1 |                   27 |                            1 |
| actual wrong_or_missing_item |                     0 |                   0 |                    1 |                      0 |                    0 |                           29 |

Each row sums to 30 and macro-F1 is at least 0.85 (both asserted). The fitted pipeline is saved as models/ticket_tfidf_v1.pkl; it reloads in a fresh Python process and predicts the same labels as the in-memory pipeline for the first 5 tickets.
<!-- END classifier1 -->
