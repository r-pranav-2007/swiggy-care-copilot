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
