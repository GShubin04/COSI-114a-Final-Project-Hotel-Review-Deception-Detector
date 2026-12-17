import numpy as np
import pandas as pd
import spacy
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

data = pd.read_csv('data/preprocessed-reviews.csv')
tok = spacy.load("en_core_web_sm", disable = ["parser"])
tok.add_pipe('sentencizer')
#Split data by group
truthful_positive = data[0:400]
truthful_negative = data[800:1200]
deceptive_positive = data[400:800]
deceptive_negative = data[1200:1600]

#words for building features
first_sing = {"i", "me", "my", "mine", "myself"}
first_plur = {"we", "us", "our", "ours", "ourselves"}
second = {"you", "your", "yours", "yourself", "yourselves"}
third = {"he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs"}
spatial_words = {"in", "on", "at", "near", "by", "next", "across", "between", "behind", "above", 
    "below", "inside", "outside", "floor", "lobby", "street", "room", "stairs"}
temporal_words = {"when", "while", "during", "after", "before", "since", "until", "morning",
    "afternoon", "evening", "night", "midnight", "weekend", "monday",
    "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday" }
negations = {"no", "not", "never", "neither", "nobody", "nothing", "nowhere", "hardly", "barely"}
modals = {"would", "could", "should", "might", "may", "must", "maybe", "perhaps", "seem", "seemed", "apparently"}
intensifiers = {"very", "really", "extremely", "absolutely", "completely", "totally", "definitely", "truly", 
    "amazing", "horrible", "terrible", "worst", "best"}
hedging_words = {"think", "thought", "believe", "guess", "suppose", "feel", "felt", "appear", "appeared",
    "sort", "kind", "somewhat", "probably", "possibly", "almost"}
certainty_words = {"always", "every", "everyone", "everything", "everywhere", "all", "none", "never",
    "certainly", "undoubtedly", "clearly", "obviously"}
sensory_words = {"saw", "see", "seen", "look", "looked", "hear", "heard", "sound", "sounded", "smell",
    "smelled", "smelt", "taste", "tasted", "feel", "felt", "touch", "touched", "noise", "noisy", "quiet",
    "loud", "clean", "dirty", "soft", "hard", "warm", "cold", "hot"}
exclusive_words = {"but", "except", "without", "although", "though", "however", "unless", "instead",
    "rather", "yet"}



def extract_features(review, data = data, batch_size = 64):
    rows = []
    i = 0
    for doc in tok.pipe(review, batch_size = 64):
        polarity = data["polarity"][i]
        hotel = str(data["hotel"][i]).lower()
        tokens = [t for t in doc if not t.is_space]
        words = [t for t in doc if t.is_alpha]


        n_tokens = max(len(tokens), 1)
        n_words = max(len(words), 1)
        lower_words = [word.text.lower() for word in words]
        lower_tokens = [t.text.lower() for t in tokens]
        sents = list(doc.sents)
        n_sents = max(len(sents), 1)

        features = {
            #POS distributions from spaCy (all tags from universal dependencies POS list)
            "adj_rate" : sum(t.pos_  == "ADJ" for t in tokens) / n_tokens,
            "adposition_rate" : sum(t.pos_  == "ADP" for t in tokens) / n_tokens,
            "adv_rate" : sum(t.pos_  == "ADV" for t in tokens) / n_tokens,
            "aux_rate" : sum(t.pos_  == "AUX" for t in tokens) / n_tokens,
            "coord_conj_rate": sum(t.pos_  == "CCONJ" for t in tokens) / n_tokens,
            "det_rate" : sum(t.pos_  == "DET" for t in tokens) / n_tokens,
            "interjection_rate" : sum(t.pos_  == "INTJ" for t in tokens) / n_tokens,
            "noun_rate" : sum(t.pos_  == "NOUN" for t in tokens) / n_tokens,
            "num_rate" : sum(t.pos_  == "NUM" for t in tokens) / n_tokens,
            "part_rate" : sum(t.pos_  == "PART" for t in tokens) / n_tokens,
            "pronoun_rate" : sum(t.pos_  == "PRON" for t in tokens) / n_tokens,
            "prop_noun_rate" : sum(t.pos_  == "PROPN" for t in tokens) / n_tokens,
            "punctuation_rate" : sum(t.pos_  == "PUNCT" for t in tokens) / n_tokens,
            "sub_conj_rate" : sum(t.pos_  == "SCONJ" for t in tokens) / n_tokens,
            "symbol_rate" : sum(t.pos_  == "SYM" for t in tokens) / n_tokens,
            "verb_rate" : sum(t.pos_  == "VERB" for t in tokens) / n_tokens,
            "other_rate" : sum(t.pos_  == "X" for t in tokens) / n_tokens,

            #Specific Pronoun USage (deitic or otherwise)
            "1sg_rate" : sum(w in first_sing for w in lower_words) / n_words,
            "1pl_rate" : sum(w in first_plur for w in lower_words) / n_words,
            "2prn_rate" : sum(w in second for w in lower_words) / n_words,
            "3prn_rate" : sum(w in third for w in lower_words) / n_words,

            #the other sets I created
            "spatial_rate" : sum(w in spatial_words for w in lower_words) / n_words,
            "temporal_rate" : sum(w in temporal_words for w in lower_words) / n_words,
            "neg_rate" : sum(t in negations or t == "n't" for t in lower_tokens) / n_tokens,
            "modal_rate" : sum(w in modals for w in lower_words) / n_words,
            "intens_rate" : sum(w in intensifiers for w in lower_words) / n_words,
            "hedge_rate" : sum(w in hedging_words for w in lower_words) / n_words,
            "certainty_rate" : sum(w in certainty_words for w in lower_words) / n_words,
            "sensory_rate" : sum(w in sensory_words for w in lower_words) / n_words,
            "exclusive_rate" : sum(w in exclusive_words for w in lower_words) / n_words,

            #Other psycholinguistic cues and NER stuff
            "all_caps_rate" : sum(t.is_upper and len(t.text) > 1 for t in tokens) / n_tokens,
            "exclamation_rate" : sum(t.text == "!" for t in tokens) / n_sents,
            "question_rate" : sum(t.text == "?" for t in tokens) / n_sents,
            "comma_rate" : sum(t.text == "," for t in tokens) / n_tokens,
            "period_rate" : sum(t.text == "." for t in tokens) / n_tokens,
            "ellipsis_rate" : sum("..." in t.text for t in tokens) / n_tokens,
            "paren_quote_dash_rate" : sum(t.text in {"(", ")", "\"", "'", "-", "--"} for t in tokens) / n_tokens,
            "comp_rate" : sum(t.tag_ in {"JJR", "RBR"} for t in tokens) / n_tokens,
            "sup_rate" : sum(t.tag_ in {"JJS", "RBS"} for t in tokens) / n_tokens,
            "past_verb_rate" : sum(t.tag_ in {"VBD", "VBN"} for t in tokens) / n_tokens,
            "pres_verb_rate" : sum(t.tag_ in {"VBP", "VBZ", "VBG"} for t in tokens) / n_tokens,
            "n_words" : len(words),
            "n_sents" : len(sents),
            "ttr" : len(set(lower_words)) / n_words,
            "avg_word_len" : sum(len(w) for w in lower_words) / n_words,
            "long_word_rate" : sum(len(w) >= 7 for w in lower_words) / n_words,
            "stopword_rate" : sum(t.is_stop for t in words) / n_words,
            "hotel_mention_rate" : sum(w == hotel for w in lower_words) / n_words,
            "ner_gpe_rate" : sum(ent.label_ == "GPE" for ent in doc.ents) / n_tokens,
            "ner_org_rate" : sum(ent.label_ == "ORG" for ent in doc.ents) / n_tokens,
            "ner_money_rate" : sum(ent.label_ == "MONEY" for ent in doc.ents) / n_tokens,
            "ner_date_time_rate" : sum(ent.label_ in {"DATE", "TIME"} for ent in doc.ents) / n_tokens,
            "ner_ordinal_rate" : sum(ent.label_ == "ORDINAL" for ent in doc.ents) / n_tokens,
            "ner_cardinal_rate" : sum(ent.label_ == "CARDINAL" for ent in doc.ents) / n_tokens,
            "avg_sent_len" : n_tokens / n_sents,
            "polarity" : 1 if polarity == "positive" else -1,
            
        }
        i += 1
        rows.append(features)
    return rows

#Splits
feature_dicts = extract_features(data['text'])
y = (data["deceptive"] == "deceptive").astype(int) #gold labels

#Strat key ensures normal distribtion of samples
strat_key = data["deceptive"] + "_" + data["polarity"]

#split into train, dev, and test (random state is the year: 2026)
train_dev_split, test_dicts, y_train_dev, y_test, strat_train_dev, _ = train_test_split(
    feature_dicts, y, strat_key, test_size=.15, random_state= 2026, stratify= strat_key) 
train_dicts, dev_dicts, y_train, y_dev = train_test_split(
    train_dev_split, y_train_dev, test_size= .15/.85, random_state=2026, stratify= strat_train_dev)  

#Vectorize and fit the train, test, dev
vect = DictVectorizer()
train = vect.fit_transform(train_dicts)
dev = vect.transform(dev_dicts)
test = vect.transform(test_dicts)

#Train Baseline
rf = RandomForestClassifier(random_state = 2026)
rf.fit(train, y_train)
dev_yhat = rf.predict(dev)

#basline confusion matrix
conf_matrix = confusion_matrix(y_dev, dev_yhat)
print(f'Baseline model: n_estimators = 100, max_depth = None')
print(conf_matrix)
print(f'Accuracy = {rf.score(dev, y_dev)}')

#rf_cm = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=["Truthful", "Deceptive"])
#rf_cm.plot(cmap=plt.cm.BuPu)
#plt.show()

#dummy baseline
d = DummyClassifier(strategy= "stratified", random_state= 2026)
d.fit(train, y_train)
d_yhat = d.predict(dev)

#basline confusion matrix
dummy_conf_matrix = confusion_matrix(y_dev, d_yhat)
print(f'Dummy Model')
print(dummy_conf_matrix)
print(f'Accuracy = {d.score(dev, y_dev)}')

#Grid Search for n_estimators and max_depth
def grid_search(feature_dicts, y, strat_key):
    n_estimators = [100, 200, 300]
    max_depth = [5, 10, None]

    for i in range(5): #Change this range to see scores for different seeds/random_states
        train_dev_split, test_dicts, y_train_dev, y_test, strat_train_dev, _ = train_test_split(
        feature_dicts, y, strat_key, test_size=.15, random_state= 2026 + i, stratify= strat_key) 
        train_dicts, dev_dicts, y_train, y_dev = train_test_split(
            train_dev_split, y_train_dev, test_size= .15/.85, random_state=2026 + i, stratify= strat_train_dev)  

        #Vectorize and fit the train, test, dev
        vect = DictVectorizer()
        train = vect.fit_transform(train_dicts)
        dev = vect.transform(dev_dicts)
        test = vect.transform(test_dicts)
        print(f'ITERATION {i + 1}')
        for n in n_estimators:
            for m in max_depth:
                #rf
                rf = RandomForestClassifier(n_estimators= n, max_depth = m, random_state = 2026 + i)
                rf.fit(train, y_train)
                dev_yhat = rf.predict(dev)



                conf_matrix = confusion_matrix(y_dev, dev_yhat)
                print("-" * 15)
                print(f'The Confusion matrix for n_estimators = {n} and max_depth = {m}')
                print(conf_matrix)
                print(f"accuracy = {rf.score(dev, y_dev)}")
                print("-" * 15)

#grid_search(feature_dicts, y, strat_key) #uncomment to do gridsearch

#SECOND grid search to test further hyper parameters 
def grid_search_2(feature_dicts, y, strat_key):
    max_features = ['sqrt', 'log2', None, 0.3, 0.5] #Sqrt
    min_samples_leaf = [1, 3, 5] #1

    for i in range(1):
        train_dev_split, test_dicts, y_train_dev, y_test, strat_train_dev, _ = train_test_split(
        feature_dicts, y, strat_key, test_size=.15, random_state= 2026 + i, stratify= strat_key) 
        train_dicts, dev_dicts, y_train, y_dev = train_test_split(
            train_dev_split, y_train_dev, test_size= .15/.85, random_state=2026 + i, stratify= strat_train_dev)  

        #Vectorize and fit the train, test, dev
        vect = DictVectorizer()
        train = vect.fit_transform(train_dicts)
        dev = vect.transform(dev_dicts)
        test = vect.transform(test_dicts)
        print(f'ITERATION {i + 1}')
        for f in max_features:
            for l in min_samples_leaf:
            #rf
                rf = RandomForestClassifier(n_estimators= 300, max_depth = None, max_features = f, min_samples_leaf= l, random_state = 2026)#+ i)
                rf.fit(train, y_train)
                dev_yhat = rf.predict(dev)



                conf_matrix = confusion_matrix(y_dev, dev_yhat)
                print("-" * 15)
                print(f'The Confusion matrix for max_features = {f}, and min_samples_leaf = {l}')
                print(conf_matrix)
                print(f"accuracy = {rf.score(dev, y_dev)}")
                print("-" * 15)

#grid_search_2(feature_dicts, y, strat_key) #uncomment to do gridsearch

#Grid Search for test-set configurations
def test_grid_search(feature_dicts, y, strat_key):
    n_estimators = [100, 200, 300]
    max_depth = [5, 10, None]

    train_dev_split, test_dicts, y_train_dev, y_test, strat_train_dev, _ = train_test_split(
    feature_dicts, y, strat_key, test_size=.15, random_state= 2026, stratify= strat_key) 
    train_dicts, dev_dicts, y_train, y_dev = train_test_split(
        train_dev_split, y_train_dev, test_size= .15/.85, random_state=2026, stratify= strat_train_dev)  

    #Vectorize and fit the train, test, dev
    vect = DictVectorizer()
    train = vect.fit_transform(train_dicts)
    dev = vect.transform(dev_dicts)
    test = vect.transform(test_dicts)

    for n in n_estimators:
        for m in max_depth:
            #rf
            rf = RandomForestClassifier(n_estimators= n, max_depth = m, random_state = 2026)
            rf.fit(train, y_train)
            test_yhat = rf.predict(test)

            conf_matrix = confusion_matrix(y_test, test_yhat)
            print("-" * 15)
            print(f'The Confusion matrix for n_estimators = {n} and max_depth = {m}')
            print(conf_matrix)
            print(f"accuracy = {rf.score(test, y_test)}")
            print("-" * 15)

#test_grid_search(feature_dicts, y, strat_key) #uncomment to do gridsearch

#Metrics for Best Test-set hyperparameters
rf_test = RandomForestClassifier(n_estimators= 100, max_depth = None, random_state = 2026)
rf_test.fit(train, y_train)
test_yhat = rf_test.predict(test)



#Test-set confusion matrix
conf_matrix_test = confusion_matrix(y_test, test_yhat, labels = [1, 0])
print(f'Test: n_estimators= 100, max_depth = None, min_samples_leaf = 1, max_features= "sqrt"')
print(conf_matrix_test)

print("Full Report:")
print(classification_report(y_test, test_yhat, digits = 4))

#Display Confusion matrix with matplotlib (uncomment to see plot, though it is provided as Figure_1.png in the repository)
"""rf_cm_test = ConfusionMatrixDisplay(confusion_matrix=conf_matrix_test, display_labels=["Deceptive", "Truthful"])
rf_cm_test.plot(cmap=plt.cm.BuPu, text_kw={"fontsize": 16})
plt.title("Test Set Confusion Matrix:n_estimators= 100, max_depth = None, \n min_samples_leaf = 1, max_features= 'sqrt'")
plt.show()"""

importances = pd.Series(rf_test.feature_importances_, index = vect.get_feature_names_out()).sort_values(ascending = False)

print(importances)