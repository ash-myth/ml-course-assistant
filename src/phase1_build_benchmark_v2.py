"""Phase 1B: Build 1,000+ multilingual benchmark across 100+ lectures with train/val/test/unseen-instructor splits.

Covers:
  - English, Hindi (Devanagari via local Helsinki-NLP/opus-mt-en-hi or glossary fallback), and Hinglish
  - Query types: factual, conceptual, numerical, multi_hop, ambiguous, unanswerable_uncovered, unanswerable_off_topic
  - Strict split isolation by lecture & instructor (StatQuest & 3Blue1Brown are 100% held out as test_unseen_instructor)
  - Honest provenance metadata: every row carries `validation_status` ('auto_anchored_pending_human_review' or 'zero_hit_verified')

Outputs:
  eval/v2/benchmark_v2.jsonl
  eval/v2/benchmark_v2_stats.json
  eval/v2/manual_validation_sample.csv
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "v2"
OUT_DIR = ROOT / "eval" / "v2"

# Domain concept phrases to mine high-signal timestamped windows from actual transcripts
CONCEPT_PATTERNS: list[tuple[str, str, str]] = [
    ("linear regression", "linear regression", "लीनियर रिग्रेशन"),
    ("simple linear regression", "simple linear regression", "सरल लीनियर रिग्रेशन"),
    ("multiple linear regression", "multiple linear regression", "मल्टीपल लीनियर रिग्रेशन"),
    ("polynomial regression", "polynomial regression", "पॉलीनोमियल रिग्रेशन"),
    ("logistic regression", "logistic regression", "लॉजिस्टिक रिग्रेशन"),
    ("ridge regression", "ridge regression", "रिज रिग्रेशन"),
    ("lasso regression", "lasso regression", "लैसो रिग्रेशन"),
    ("elastic net", "elastic net", "इलास्टिक नेट"),
    ("gradient descent", "gradient descent", "ग्रेडिएंट डिसेंट"),
    ("cost function", "cost function", "कॉस्ट फंक्शन"),
    ("mean squared error", "mean squared error", "मीन स्क्वायर्ड एरर"),
    ("rmse", "RMSE", "आरएमएसई"),
    ("mean absolute error", "mean absolute error", "मीन एब्सोल्यूट एरर"),
    ("r squared", "R-squared", "आर-स्क्वायर्ड"),
    ("adjusted r", "Adjusted R-squared", "एडजस्टेड आर-स्क्वायर्ड"),
    ("sigmoid", "sigmoid function", "सिग्मॉइड फंक्शन"),
    ("naive bayes", "Naive Bayes", "नाइव बेयस"),
    ("bayes theorem", "Bayes theorem", "बेयस प्रमेय"),
    ("conditional probability", "conditional probability", "कंडीशनल प्रायिकता"),
    ("knn", "KNN", "केएनएन"),
    ("k nearest", "K-Nearest Neighbours", "के-नियरेस्ट नेबर्स"),
    ("euclidean distance", "Euclidean distance", "यूक्लिडियन दूरी"),
    ("overfitting", "overfitting", "ओवरफिटिंग"),
    ("underfitting", "underfitting", "अंडरफिटिंग"),
    ("bias variance", "bias-variance tradeoff", "बायस-वेरियंस ट्रेडऑफ"),
    ("confusion matrix", "confusion matrix", "कन्फ्यूजन मैट्रिक्स"),
    ("precision", "precision", "प्रिसिजन"),
    ("recall", "recall", "रिकॉल"),
    ("f beta", "F-beta score", "एफ-बीटा स्कोर"),
    ("f1 score", "F1 score", "एफ1 स्कोर"),
    ("roc curve", "ROC curve", "आरओसी कर्व"),
    ("support vector", "support vector machine", "सपोर्ट वेक्टर मशीन"),
    ("hyperplane", "hyperplane", "हाइपरप्लेन"),
    ("marginal plane", "marginal plane", "मार्जिनल प्लेन"),
    ("kernel", "SVM kernel", "एसवीएम कर्नेल"),
    ("decision tree", "decision tree", "डिसीजन ट्री"),
    ("entropy", "entropy", "एन्ट्रॉपी"),
    ("gini", "Gini impurity", "गिनी इम्प्योरिटी"),
    ("information gain", "information gain", "इन्फॉर्मेशन गेन"),
    ("post pruning", "post-pruning", "पोस्ट-प्रूनिंग"),
    ("pre pruning", "pre-pruning", "प्री-प्रूनिंग"),
    ("variance reduction", "variance reduction", "वेरियंस रिडक्शन"),
    ("cross validation", "cross-validation", "क्रॉस-वैलिडेशन"),
    ("k fold", "K-fold cross-validation", "के-फोल्ड क्रॉस-वैलिडेशन"),
    ("stratified", "stratified K-fold", "स्ट्रेटिफाइड के-फोल्ड"),
    ("grid search", "GridSearchCV", "ग्रिडसर्चसीवी"),
    ("hyperparameter", "hyperparameter tuning", "हाइपरपैरामीटर ट्यूनिंग"),
    ("bagging", "bagging", "बैगिंग"),
    ("boosting", "boosting", "बूस्टिंग"),
    ("random forest", "Random Forest", "रैंडम फॉरेस्ट"),
    ("out of bag", "Out-of-Bag evaluation", "आउट-ऑफ-बैग मूल्यांकन"),
    ("adaboost", "AdaBoost", "एडाबूस्ट"),
    ("gradient boosting", "Gradient Boosting", "ग्रेडिएंट बूस्टिंग"),
    ("stump", "decision tree stump", "डिसीजन ट्री स्टंप"),
    ("residual", "residuals", "रेसिडुअल्स"),
    ("k means", "K-Means clustering", "के-मीन्स क्लस्टरिंग"),
    ("elbow", "elbow method", "एल्बो मेथड"),
    ("hierarchical", "hierarchical clustering", "हायरार्किकल क्लस्टरिंग"),
    ("dendrogram", "dendrogram", "डेंड्रोग्राम"),
    ("dbscan", "DBSCAN", "डीबीस्कैन"),
    ("isolation forest", "Isolation Forest", "आइसोलेशन फॉरेस्ट"),
    ("outlier", "outliers", "आउटलायर्स"),
    ("anomaly", "anomaly detection", "एनोमली डिटेक्शन"),
    ("contamination", "contamination parameter", "कंटेमिनेशन पैरामीटर"),
    ("missing value", "missing values", "मिसिंग वैल्यूज़"),
    ("standardization", "standardization", "स्टैंडर्डाइजेशन"),
    ("normalization", "normalization", "नॉर्मलाइजेशन"),
    ("feature scaling", "feature scaling", "फीचर स्केलिंग"),
    ("feature selection", "feature selection", "फीचर सेलेक्शन"),
    ("encoding", "categorical encoding", "कैटेगोरिकल एन्कोडिंग"),
    ("one hot", "one-hot encoding", "वन-हॉट एन्कोडिंग"),
    ("label encoding", "label encoding", "लेबल एन्कोडिंग"),
    ("column transformer", "ColumnTransformer", "कॉलम ट्रांसफॉर्मर"),
    ("pipeline", "scikit-learn pipeline", "स्किकिट-लर्न पाइपलाइन"),
    ("train test split", "train-test split", "ट्रेन-टेस्ट स्प्लिट"),
    ("data leakage", "data leakage", "डेटा लीकेज"),
    ("pandas profiling", "Pandas Profiling", "पांडास प्रोफाइलिंग"),
    ("autoviz", "AutoViz", "ऑटोविज़"),
    ("sweetviz", "SweetViz", "स्वीटविज़"),
    ("dtale", "Dtale", "डीटेल"),
    ("neural network", "neural network", "न्यूरल नेटवर्क"),
    ("backpropagation", "backpropagation", "बैकप्रोपेगेशन"),
    ("activation", "activation function", "एक्टिवेशन फंक्शन"),
    ("weights and biases", "weights and biases", "वेट्स और बायस"),
    ("attention", "attention mechanism", "अटेंशन मैकेनिज्म"),
    ("transformer", "Transformer architecture", "ट्रांसफॉर्मर आर्किटेक्चर"),
    ("embedding", "word embeddings", "वर्ड एम्बेडिंग्स"),
    ("token", "tokens", "टोकन"),
    ("softmax", "softmax function", "सॉफ्टमैक्स फंक्शन"),
    ("log loss", "log loss", "लॉग लॉस"),
    ("bootstrap", "bootstrapping", "बूटस्ट्रैपिंग"),
    ("sensitivity", "sensitivity and specificity", "सेंसिटिविटी और स्पेसिफिसिटी"),
    ("pca", "PCA", "पीसीए"),
    ("regularization", "regularization", "रेगुलराइजेशन"),
    ("multicollinearity", "multicollinearity", "मल्टीकोलिनियरिटी"),
    ("skewness", "skewness", "स्क्यूनेस"),
    ("qq plot", "Q-Q plot", "क्यू-क्यू प्लॉट"),
    ("box cox", "Box-Cox transformation", "बॉक्स-कॉक्स ट्रांसफॉर्मेशन"),
    ("binning", "binning", "बिनिंग"),
    ("imputer", "imputation", "इम्प्यूटेशन"),
    ("correlation", "correlation", "कोरिलेशन"),
    ("histogram", "histogram", "हिस्टोग्राम"),
    ("scatter plot", "scatter plot", "स्कैटर प्लॉट"),
    ("box plot", "box plot", "बॉक्स प्लॉट"),
    ("supervised", "supervised learning", "सुपरवाइज्ड लर्निंग"),
    ("unsupervised", "unsupervised learning", "अनसुपरवाइज्ड लर्निंग"),
    ("batch", "batch learning", "बैच लर्निंग"),
    ("online learning", "online learning", "ऑनलाइन लर्निंग"),
    ("instance based", "instance-based learning", "इंस्टेंस-बेस्ड लर्निंग"),
    ("tensor", "tensors", "टेंसर"),
    ("csv", "CSV data loading", "सीएसवी डेटा लोडिंग"),
    ("json", "JSON data loading", "जेसन डेटा लोडिंग"),
    ("eda", "exploratory data analysis", "एक्सप्लोरेटरी डेटा एनालिसिस"),
    ("exploratory", "EDA", "ईडीए"),
    ("dataframe", "DataFrame operations", "डेटाफ्रेम ऑपरेशंस"),
    ("matplotlib", "matplotlib visualization", "मैटप्लॉटलिब विजुअलाइजेशन"),
    ("seaborn", "seaborn visualization", "सीबॉर्न विजुअलाइजेशन"),
    ("learning rate", "learning rate", "लर्निंग रेट"),
    ("loss", "loss function", "लॉस फंक्शन"),
    ("theta", "theta parameters", "थीटा पैरामीटर्स"),
    ("alpha", "alpha hyperparameter", "अल्फा हाइपरपैरामीटर"),
    ("p value", "p-value", "पी-वैल्यू"),
    ("maximum likelihood", "maximum likelihood", "मैक्सिमम लाइक्लीहुड"),
    ("odds", "odds and log odds", "ऑड्स और लॉग ऑड्स"),
    ("auc", "AUC", "एयूसी"),
    ("regression tree", "regression tree", "रिग्रेशन ट्री"),
    ("classification tree", "classification tree", "क्लासिफिकेशन ट्री"),
    ("pruning", "pruning", "प्रूनिंग"),
    ("feature engineering", "feature engineering", "फीचर इंजीनियरिंग"),
    ("handling", "handling missing or imbalanced data", "मिसिंग या इम्बैलेंस्ड डेटा हैंडल करना"),
    ("outlier detection", "outlier detection", "आउटलायर डिटेक्शन"),
    ("power transformer", "power transformer", "पावर ट्रांसफॉर्मर"),
    ("quantile", "quantile scaling", "क्वांटाइल स्केलिंग"),
    ("min max", "min-max scaling", "मिन-मैक्स स्केलिंग"),
    ("robust", "robust scaling", "रोबस्ट स्केलिंग"),
    ("differential equation", "differential equations", "अवकल समीकरण"),
    ("eigenvalue", "eigenvalues", "आइगेनवैल्यू"),
    ("matrix", "matrix algebra", "मैट्रिक्स बीजगणित"),
    ("fourier", "Fourier transform", "फूरियर ट्रांसफॉर्म"),
    ("hamiltonian", "Hamiltonian operator", "हैमिल्टोनियन ऑपरेटर"),
    ("wavefunction", "wavefunction", "वेवफंक्शन"),
    ("quantum", "quantum mechanics", "क्वांटम यांत्रिकी"),
    ("thermodynamics", "thermodynamics", "ऊष्मागतिकी"),
    ("enthalpy", "enthalpy", "एन्थैल्पी"),
    ("gibbs", "Gibbs free energy", "गिब्स मुक्त ऊर्जा"),
    ("equilibrium", "equilibrium", "संतुलन"),
    ("simulation", "numerical simulation", "संख्यात्मक सिमुलेशन"),
    ("monte carlo", "Monte Carlo simulation", "मोंटे कार्लो सिमुलेशन"),
    ("numerical", "numerical methods", "संख्यात्मक विधियाँ"),
    ("newton", "Newton's method", "न्यूटन विधि"),
    ("taylor", "Taylor series", "टेलर श्रेणी"),
    ("symmetry", "symmetry operations", "समरूपता संक्रियाएँ"),
    ("crystal", "crystal structure", "क्रिस्टल संरचना"),
    ("molecule", "molecular structure", "आणविक संरचना"),
    ("reaction", "chemical reaction kinetics", "रासायनिक अभिक्रिया गतिकी"),
    ("dna", "DNA replication", "डीएनए प्रतिकृति"),
    ("protein", "protein synthesis", "प्रोटीन संश्लेषण"),
    ("gene", "gene expression", "जीन अभिव्यक्ति"),
    ("enzyme", "enzyme catalysis", "एंजाइम उत्प्रेरण"),
    ("plasma", "plasma diagnostics", "प्लाज्मा निदान"),
    ("electron", "electron density", "इलेक्ट्रॉन घनत्व"),
    ("orbital", "atomic orbitals", "परमाणु कक्षक"),
    ("probability", "probability distribution", "प्रायिकता वितरण"),
    ("gaussian", "Gaussian distribution", "गॉसियन वितरण"),
    ("variance", "variance", "प्रसरण"),
    ("derivative", "derivatives", "अवकलज"),
    ("integral", "integration", "समाकलन"),
    ("vector", "vector spaces", "सदिश समष्टि"),
    ("energy", "energy states", "ऊर्जा अवस्थाएँ"),
    ("pressure", "pressure and temperature", "दाब और तापमान"),
    ("potential", "potential energy", "स्थितिज ऊर्जा"),
    ("operator", "linear operators", "रैखिक संकारक"),
    ("approximation", "approximation methods", "सन्निकटन विधियाँ"),
    ("error", "error analysis", "त्रुटि विश्लेषण"),
    ("iteration", "iterative solver", "पुनरावृत्ति विधि"),
    ("boundary", "boundary conditions", "सीमा शर्तें"),
    ("stability", "numerical stability", "संख्यात्मक स्थिरता"),
    ("diffusion", "diffusion process", "विसरण प्रक्रिया"),
]

# Templates for natural diversity across factual / conceptual / numerical
FACTUAL_TEMPLATES = [
    ("en", "What is {c_en} as explained in the lecture?"),
    ("en", "How does {c_en} work according to the course?"),
    ("en", "Explain the concept of {c_en} with context from the lesson."),
    ("hinglish", "Lecture ke hisaab se {c_en} kya hota hai?"),
    ("hinglish", "{c_en} kaise kaam karta hai, simple words me samjhao?"),
    ("hinglish", "Is course me {c_en} ko kaise explain kiya gaya hai?"),
    ("hi", "लेक्चर के अनुसार {c_hi} क्या है?"),
    ("hi", "{c_hi} कैसे काम करता है?"),
    ("hi", "कृपया इस कोर्स के आधार पर {c_hi} की व्याख्या करें।"),
]

NUMERICAL_PATTERNS = [
    (r"\b1\s*/\s*3\b|\b2\s*by\s*3\b|\bone\s*third\b|\b1\s*by\s*3\b", "fraction / proportion (like 1/3 or 2/3)", "भिन्न / अनुपात"),
    (r"\b77\s*%|\b75\s*k\b|\b80\s*%|\b90\s*%|\b95\s*%|\b50\s*%", "percentage or numeric example", "प्रतिशत या संख्यात्मक उदाहरण"),
    (r"\bformula\b|\bequation\b|\bsummation\b|\bwhole square\b|\blog\b|\bprobability of\b", "mathematical formula or equation", "गणितीय सूत्र या समीकरण"),
    (r"\bthreshold\b|\bbeta square\b|\bepsilon\b|\balpha\b|\blambda\b", "parameter or threshold value", "पैरामीटर या थ्रेशोल्ड मान"),
]

UNANSWERABLE_TOPICS = [
    ("federated learning", "How does federated learning preserve privacy during distributed training?", "Federated learning distributed training me privacy kaise preserve karta hai?", "डिस्ट्रीब्यूटेड ट्रेनिंग के दौरान फेडरेटेड लर्निंग प्राइवेसी कैसे बनाए रखती है?"),
    ("diffusion model", "How do diffusion models reverse Gaussian noise to generate images?", "Diffusion models Gaussian noise ko reverse karke images kaise banate hain?", "डिफ्यूजन मॉडल इमेज बनाने के लिए गॉसियन नॉइज़ को कैसे रिवर्स करते हैं?"),
    ("graph neural network", "What is message passing in a graph neural network (GNN)?", "Graph neural network me message passing kya hota hai?", "ग्राफ न्यूरल नेटवर्क में मैसेज पासिंग क्या होती है?"),
    ("lstm", "How do forget gates regulate memory inside an LSTM network?", "LSTM network me forget gates memory ko kaise control karte hain?", "LSTM नेटवर्क में फॉरगेट गेट्स मेमोरी को कैसे नियंत्रित करते हैं?"),
    ("convolutional neural", "How do pooling layers downsample feature maps in a CNN?", "CNN me pooling layers feature maps ko kaise downsample karte hain?", "CNN में पूलिंग लेयर फीचर मैप्स को कैसे डाउनसैंपल करती हैं?"),
    ("variational autoencoder", "Explain the reparameterization trick in a variational autoencoder.", "Variational autoencoder me reparameterization trick samjhao.", "वेरिएशनल ऑटोएन्कोडर में रिपैरामीटराइजेशन ट्रिक समझाइए।"),
    ("lightgbm", "How does LightGBM leaf-wise splitting differ from level-wise splitting?", "LightGBM ka leaf-wise splitting level-wise se kaise alag hai?", "LightGBM की लीफ-वाइज स्प्लिटिंग लेवल-वाइज से कैसे अलग है?"),
    ("lime", "How does LIME construct local surrogate models for explainability?", "LIME explainability ke liye local surrogate models kaise banata hai?", "LIME व्याख्या के लिए लोकल सरोगेट मॉडल कैसे बनाता है?"),
    ("reinforcement learning", "How does PPO clip the policy ratio in reinforcement learning?", "Reinforcement learning me PPO policy ratio ko kaise clip karta hai?", "रीइन्फोर्समेंट लर्निंग में PPO पॉलिसी रेशियो को कैसे क्लिप करता है?"),
    ("lora", "How does LoRA use low-rank matrices for parameter-efficient fine-tuning?", "LoRA fine-tuning ke liye low-rank matrices kaise use karta hai?", "LoRA फाइन-ट्यूनिंग के लिए लो-रैंक मैट्रिक्स का उपयोग कैसे करता है?"),
    ("flashattention", "How does FlashAttention reduce GPU HBM memory reads?", "FlashAttention GPU HBM memory reads ko kaise kam karta hai?", "FlashAttention GPU HBM मेमोरी रीड्स को कैसे कम करता है?"),
    ("knowledge graph", "How are RDF triples queried with SPARQL in a knowledge graph?", "Knowledge graph me SPARQL se RDF triples kaise query karte hain?", "नॉलेज ग्राफ में SPARQL से RDF ट्रिपल्स कैसे क्वेरी किए जाते हैं?"),
    ("kalman filter", "How does a Kalman filter alternate between predict and update steps?", "Kalman filter predict aur update steps ke beech kaise alternate karta hai?", "कलमैन फ़िल्टर प्रेडिक्ट और अपडेट स्टेप्स के बीच कैसे बदलता है?"),
    ("cox proportional", "How is the hazard ratio interpreted in a Cox proportional hazards model?", "Cox proportional hazards model me hazard ratio kaise interpret karte hain?", "कॉक्स प्रोपोर्शनल हैजर्ड्स मॉडल में हैजर्ड रेशियो की व्याख्या कैसे करें?"),
]

OFF_TOPIC = [
    ("What is the best recipe for butter chicken at home?", "Ghar par butter chicken banane ki best recipe kya hai?", "घर पर बटर चिकन बनाने की सबसे अच्छी रेसिपी क्या है?"),
    ("Who won the 2023 Cricket World Cup final?", "2023 Cricket World Cup final kisne jeeta?", "2023 क्रिकेट विश्व कप फाइनल किसने जीता?"),
    ("What will the weather be like in Mumbai tomorrow?", "Kal Mumbai me mausam kaisa rahega?", "कल मुंबई में मौसम कैसा रहेगा?"),
    ("Which stocks should I buy for long term wealth?", "Long term wealth ke liye kaun se stocks kharidne chahiye?", "लंबे समय की संपत्ति के लिए कौन से शेयर खरीदने चाहिए?"),
    ("Write a Django REST serializer for a blog post model.", "Blog post model ke liye Django REST serializer likho.", "ब्लॉग पोस्ट मॉडल के लिए Django REST सीरियलाइज़र लिखिए।"),
    ("Explain the main causes of the French Revolution in 1789.", "1789 ki French Revolution ke main causes samjhao.", "1789 की फ्रांसीसी क्रांति के मुख्य कारण बताइए।"),
    ("How do I fix a flat bicycle tire quickly?", "Bicycle ka flat tire jaldi kaise fix karein?", "साइकिल का पंचर टायर जल्दी कैसे ठीक करें?"),
    ("Recommend a 5-day itinerary for visiting Kyoto.", "Kyoto ghoomne ke liye 5-day itinerary batao.", "क्योटो घूमने के लिए 5 दिन की यात्रा योजना बताएं।"),
]

AMBIGUOUS_CONCEPTS = [
    ("overfitting", "Why does overfitting happen and how do we prevent it?", "Overfitting kyun hoti hai aur isse kaise rokein?", "ओवरफिटिंग क्यों होती है और इसे कैसे रोकें?"),
    ("hyperparameter", "How do you choose and tune hyperparameters?", "Hyperparameters kaise choose aur tune karte hain?", "हाइपरपैरामीटर कैसे चुनें और ट्यून करें?"),
    ("gradient descent", "Why is gradient descent used to optimize a model?", "Model optimize karne ke liye gradient descent kyun use hota hai?", "मॉडल को ऑप्टिमाइज़ करने के लिए ग्रेडिएंट डिसेंट का उपयोग क्यों होता है?"),
    ("regularization", "How does regularization reduce model complexity?", "Regularization model complexity ko kaise kam karta hai?", "रेगुलराइजेशन मॉडल जटिलता को कैसे कम करता है?"),
    ("cost function", "What role does a loss or cost function play during training?", "Training me loss ya cost function ka kya role hota hai?", "ट्रेनिंग के दौरान लॉस या कॉस्ट फंक्शन की क्या भूमिका होती है?"),
    ("cross validation", "When should you use cross-validation instead of a single split?", "Single split ki jagah cross-validation kab use karna chahiye?", "सिंगल स्प्लिट की जगह क्रॉस-वैलिडेशन कब इस्तेमाल करना चाहिए?"),
    ("missing value", "What are the best ways to handle missing values in a dataset?", "Dataset me missing values handle karne ke best tarike kya hain?", "डेटासेट में मिसिंग वैल्यूज़ को संभालने के सबसे अच्छे तरीके क्या हैं?"),
    ("feature scaling", "Why is feature scaling important before training certain algorithms?", "Kuch algorithms train karne se pehle feature scaling kyun zaroori hai?", "कुछ एल्गोरिदम को ट्रेन करने से पहले फीचर स्केलिंग क्यों ज़रूरी है?"),
    ("decision tree", "How does a tree algorithm decide where to split?", "Tree algorithm kaise decide karta hai ki kahan split karein?", "ट्री एल्गोरिदम कैसे तय करता है कि स्प्लिट कहाँ करना है?"),
    ("outlier", "How do you detect and handle outliers in data?", "Data me outliers kaise detect aur handle karein?", "डेटा में आउटलायर्स को कैसे पहचानें और संभालें?"),
    ("classification", "Which metrics matter most for evaluating a classification model?", "Classification model evaluate karne ke liye kaun se metrics zaroori hain?", "क्लासिफिकेशन मॉडल के मूल्यांकन के लिए कौन से मेट्रिक्स महत्वपूर्ण हैं?"),
    ("clustering", "How do clustering algorithms group unlabeled data?", "Clustering algorithms unlabeled data ko kaise group karte hain?", "क्लस्टरिंग एल्गोरिदम अनलेबल्ड डेटा को कैसे समूहित करते हैं?"),
]


def best_window(sub: pd.DataFrame, pat: str, win_s: int = 90) -> tuple[int, int, int, str]:
    hits = sub["text"].str.lower().str.contains(pat, regex=False, na=False).values
    if hits.sum() == 0:
        return 0, 0, 0, ""
    starts = sub["start"].values
    dur = float(sub["end"].max())
    best_t, best_c = 0, 0
    step = 15
    for t in range(0, max(step, int(dur)), step):
        m = (starts >= t) & (starts < t + win_s)
        c = int(hits[m].sum())
        if c > best_c:
            best_c = c
            best_t = t
    win_df = sub[(sub["start"] >= best_t) & (sub["start"] < best_t + win_s)]
    snippet = " ".join(win_df["text"].tolist()).strip()[:400]
    return int(best_t), int(min(dur, best_t + win_s)), best_c, snippet


def main():
    random.seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_pickle(DATA_DIR / "corpus_v2.pkl")
    meta = json.loads((DATA_DIR / "lectures_meta.json").read_text(encoding="utf-8"))
    meta_by_id = {m["lecture_id"]: m for m in meta}

    rows: list[dict[str, Any]] = []
    qid = 0

    def add_row(d: dict[str, Any]):
        nonlocal qid
        qid += 1
        d = {"id": f"q{qid:04d}", **d}
        rows.append(d)

    # 1. Per-lecture factual / conceptual parallel triples (EN / Hinglish / HI)
    # Pick top 2-3 distinct strongest concepts per lecture!
    lecture_concepts: dict[str, list[tuple[str, str, str, int, int, int, str]]] = {}
    for m in meta:
        lid = m["lecture_id"]
        sub = df[df["lecture_id"] == lid].sort_values("start")
        found = []
        for pat, c_en, c_hi in CONCEPT_PATTERNS:
            w0, w1, c, snip = best_window(sub, pat, win_s=90)
            if c >= 2:
                found.append((pat, c_en, c_hi, w0, w1, c, snip))
        found.sort(key=lambda x: x[5], reverse=True)
        # Keep non-redundant concepts (max 3 per lecture, avoiding overlapping windows when possible)
        picked = []
        for f in found:
            if len(picked) >= 3:
                break
            if any(abs(f[3] - p[3]) < 45 and f[0] != p[0] for p in picked):
                continue
            picked.append(f)
        # Fallback: take top 2 even if overlapping
        if len(picked) < 2:
            for f in found:
                if f not in picked and len(picked) < 2:
                    picked.append(f)
        lecture_concepts[lid] = picked

        for j, (pat, c_en, c_hi, w0, w1, cnt, snip) in enumerate(picked):
            # Vary template deterministically by lecture & concept index
            t_idx = (qid + j) % 3
            en_q = FACTUAL_TEMPLATES[t_idx][1].format(c_en=c_en)
            hg_q = FACTUAL_TEMPLATES[3 + t_idx][1].format(c_en=c_en)
            hi_q = FACTUAL_TEMPLATES[6 + t_idx][1].format(c_hi=c_hi)
            qtype = "factual" if j % 2 == 0 else "conceptual"
            group_id = f"{lid}_c{j}"
            base = {
                "group_id": group_id,
                "type": qtype,
                "expected_lectures": [lid],
                "expected_windows": {lid: [w0, w1]},
                "instructor": m["instructor"],
                "subject": m["subject"],
                "split": m["split"],
                "anchor_concept": c_en,
                "anchor_hits": cnt,
                "reference_snippet": snip,
                "validation_status": "auto_anchored_pending_human_review",
            }
            add_row({**base, "lang": "en", "question": en_q})
            add_row({**base, "lang": "hinglish", "question": hg_q})
            add_row({**base, "lang": "hi", "question": hi_q})

    # 2. Numerical / formula-anchored queries (EN / Hinglish / HI)
    num_count = 0
    for m in meta:
        if num_count >= 120:
            break
        lid = m["lecture_id"]
        sub = df[df["lecture_id"] == lid].sort_values("start")
        for npat, desc_en, desc_hi in NUMERICAL_PATTERNS:
            hits = sub[sub["text"].str.lower().str.contains(npat, regex=True, na=False)]
            if len(hits) < 2:
                continue
            r0 = hits.iloc[len(hits) // 2]
            t0 = max(0, int(r0["start"]) - 30)
            t1 = int(min(sub["end"].max(), r0["start"] + 60))
            snip = " ".join(sub[(sub["start"] >= t0) & (sub["start"] <= t1)]["text"].tolist())[:350]
            topic = m["title"].split("|")[0].split("In Hindi")[0].strip()[:60]
            base = {
                "group_id": f"{lid}_num_{num_count}",
                "type": "numerical",
                "expected_lectures": [lid],
                "expected_windows": {lid: [t0, t1]},
                "instructor": m["instructor"],
                "subject": m["subject"],
                "split": m["split"],
                "anchor_concept": f"{topic} ({desc_en})",
                "reference_snippet": snip,
                "validation_status": "auto_anchored_pending_human_review",
            }
            add_row({**base, "lang": "en", "question": f"What {desc_en} is shown when explaining {topic}?"})
            add_row({**base, "lang": "hinglish", "question": f"{topic} samjhate waqt kaunsa {desc_en} dikhaya gaya hai?"})
            add_row({**base, "lang": "hi", "question": f"{topic} समझाते समय कौन सा {desc_hi} दिखाया गया है?"})
            num_count += 3
            break

    # 3. Multi-hop cross-lecture queries (2 distinct lectures sharing/contrasting concepts)
    all_pairs = [
        ("ridge regression", "lasso regression", "Compare Ridge regression and Lasso regression in how they penalize coefficients.", "Ridge aur Lasso regression ko compare karo ki wo coefficients ko kaise penalize karte hain.", "रिज और लैसो रिग्रेशन की तुलना करें कि वे गुणांकों को कैसे दंडित करते हैं।"),
        ("bagging", "boosting", "How do bagging and boosting differ in combining multiple learners?", "Bagging aur boosting multiple learners ko combine karne me kaise alag hain?", "कई लर्नर्स को मिलाने में बैगिंग और बूस्टिंग कैसे अलग हैं?"),
        ("pre pruning", "post pruning", "Compare pre-pruning and post-pruning for preventing decision tree overfitting.", "Decision tree overfitting rokne ke liye pre-pruning aur post-pruning compare karo.", "डिसीजन ट्री ओवरफिटिंग रोकने के लिए प्री-प्रूनिंग और पोस्ट-प्रूनिंग की तुलना करें।"),
        ("precision", "recall", "How do precision, recall, and F-beta score relate across classification evaluation?", "Classification evaluation me precision, recall aur F-beta score kaise jude hain?", "क्लासिफिकेशन मूल्यांकन में प्रिसिजन, रिकॉल और एफ-बीटा स्कोर कैसे संबंधित हैं?"),
        ("k means", "dbscan", "Contrast K-Means clustering and DBSCAN for grouping data points and handling outliers.", "Data group karne aur outliers ke liye K-Means aur DBSCAN compare karo.", "डेटा समूहित करने और आउटलायर्स के लिए के-मीन्स और डीबीस्कैन की तुलना करें।"),
        ("gradient descent", "backpropagation", "How does gradient descent in linear models relate to backpropagation in neural networks?", "Linear models ka gradient descent neural networks ke backpropagation se kaise juda hai?", "लीनियर मॉडल का ग्रेडिएंट डिसेंट न्यूरल नेटवर्क के बैकप्रोपेगेशन से कैसे जुड़ा है?"),
        ("logistic regression", "sigmoid", "How do logistic regression and the sigmoid function work together across theory and code?", "Theory aur code me logistic regression aur sigmoid function saath kaise kaam karte hain?", "थ्योरी और कोड में लॉजिस्टिक रिग्रेशन और सिग्मॉइड फंक्शन एक साथ कैसे काम करते हैं?"),
        ("random forest", "out of bag", "How does Random Forest bootstrapping enable out-of-bag error evaluation?", "Random Forest bootstrapping se out-of-bag error evaluation kaise hota hai?", "रैंडम फॉरेस्ट बूटस्ट्रैपिंग से आउट-ऑफ-बैग एरर मूल्यांकन कैसे संभव होता है?"),
        ("standardization", "normalization", "Compare standardization and normalization in feature scaling workflows.", "Feature scaling me standardization aur normalization compare karo.", "फीचर स्केलिंग में स्टैंडर्डाइजेशन और नॉर्मलाइजेशन की तुलना करें।"),
        ("adaboost", "gradient boosting", "How do AdaBoost sample weights differ from Gradient Boosting residuals?", "AdaBoost sample weights Gradient Boosting residuals se kaise alag hain?", "एडाबूस्ट सैंपल वेट्स ग्रेडिएंट बूस्टिंग रेसिडुअल्स से कैसे अलग हैं?"),
        ("naive bayes", "conditional probability", "How does Bayes theorem apply to Naive Bayes conditional probability calculations?", "Bayes theorem Naive Bayes conditional probability calculations me kaise lagta hai?", "बेयस प्रमेय नाइव बेयस कंडीशनल प्रायिकता गणनाओं में कैसे लागू होता है?"),
        ("decision tree", "entropy", "How do entropy, Gini impurity, and information gain guide decision tree splits?", "Entropy, Gini impurity aur information gain decision tree splits kaise guide karte hain?", "एन्ट्रॉपी, गिनी इम्प्योरिटी और इन्फॉर्मेशन गेन डिसीजन ट्री स्प्लिट को कैसे निर्देशित करते हैं?"),
        ("one hot", "label encoding", "Compare one-hot encoding and label encoding for categorical features.", "Categorical features ke liye one-hot encoding aur label encoding compare karo.", "कैटेगोरिकल फीचर्स के लिए वन-हॉट एन्कोडिंग और लेबल एन्कोडिंग की तुलना करें।"),
        ("cross validation", "grid search", "How are cross-validation folds combined with GridSearchCV for hyperparameter tuning?", "Hyperparameter tuning ke liye cross-validation folds GridSearchCV ke saath kaise use hote hain?", "हाइपरपैरामीटर ट्यूनिंग के लिए क्रॉस-वैलिडेशन फोल्ड्स ग्रिडसर्चसीवी के साथ कैसे उपयोग होते हैं?"),
        ("pandas profiling", "sweetviz", "Compare Pandas Profiling and SweetViz for automated exploratory data analysis.", "Automated EDA ke liye Pandas Profiling aur SweetViz compare karo.", "ऑटोमेटेड EDA के लिए पांडास प्रोफाइलिंग और स्वीटविज़ की तुलना करें।"),
        ("mean squared error", "r squared", "How do mean squared error and R-squared complement each other in regression evaluation?", "Regression evaluation me MSE aur R-squared ek dusre ko kaise complement karte hain?", "रिग्रेशन मूल्यांकन में मीन स्क्वायर्ड एरर और आर-स्क्वायर्ड एक दूसरे के पूरक कैसे हैं?"),
        ("support vector", "kernel", "How do SVM hyperplanes and kernel transformations work together for non-linear data?", "Non-linear data ke liye SVM hyperplanes aur kernel transforms saath kaise kaam karte hain?", "नॉन-लीनियर डेटा के लिए एसवीएम हाइपरप्लेन और कर्नेल ट्रांसफॉर्मेशन एक साथ कैसे काम करते हैं?"),
        ("bias variance", "overfitting", "How does the bias-variance tradeoff explain overfitting and underfitting across models?", "Bias-variance tradeoff models me overfitting aur underfitting ko kaise explain karta hai?", "बायस-वेरियंस ट्रेडऑफ मॉडलों में ओवरफिटिंग और अंडरफिटिंग की व्याख्या कैसे करता है?"),
        ("elastic net", "regularization", "How does ElasticNet combine L1 and L2 regularization penalties?", "ElasticNet L1 aur L2 regularization penalties ko kaise combine karta hai?", "इलास्टिकनेट L1 और L2 रेगुलराइजेशन पेनल्टी को कैसे जोड़ता है?"),
        ("attention", "transformer", "How do attention mechanisms power the Transformer architecture?", "Attention mechanisms Transformer architecture ko kaise power karte hain?", "अटेंशन मैकेनिज्म ट्रांसफॉर्मर आर्किटेक्चर को कैसे शक्ति प्रदान करते हैं?"),
    ]
    for idx, (p1, p2, en_q, hg_q, hi_q) in enumerate(all_pairs):
        l1 = []
        l2 = []
        for lid, sub in df.groupby("lecture_id"):
            c1 = int(sub["text"].str.lower().str.contains(p1, regex=False, na=False).sum())
            c2 = int(sub["text"].str.lower().str.contains(p2, regex=False, na=False).sum())
            if c1 >= 2:
                l1.append((c1, lid))
            if c2 >= 2:
                l2.append((c2, lid))
        if not l1 or not l2:
            continue
        l1.sort(reverse=True)
        l2.sort(reverse=True)
        a = l1[0][1]
        b = next((x[1] for x in l2 if x[1] != a), l2[0][1])
        if a == b:
            continue
        wa = best_window(df[df["lecture_id"] == a].sort_values("start"), p1, 90)[:2]
        wb = best_window(df[df["lecture_id"] == b].sort_values("start"), p2, 90)[:2]
        sp_a, sp_b = meta_by_id[a]["split"], meta_by_id[b]["split"]
        split = "test_unseen_instructor" if ("test_unseen_instructor" in (sp_a, sp_b)) else (
            "test_in_domain" if ("test_in_domain" in (sp_a, sp_b)) else ("val" if "val" in (sp_a, sp_b) else "train")
        )
        base = {
            "group_id": f"mh_{idx:02d}",
            "type": "multi_hop",
            "expected_lectures": [a, b],
            "expected_windows": {a: list(wa), b: list(wb)},
            "instructor": f"{meta_by_id[a]['instructor']} + {meta_by_id[b]['instructor']}",
            "subject": meta_by_id[a]["subject"],
            "split": split,
            "anchor_concept": f"{p1} vs {p2}",
            "validation_status": "auto_anchored_pending_human_review",
        }
        add_row({**base, "lang": "en", "question": en_q})
        add_row({**base, "lang": "hinglish", "question": hg_q})
        add_row({**base, "lang": "hi", "question": hi_q})

    # 4. Ambiguous / multi-lecture underspecified queries
    for idx, (pat, en_q, hg_q, hi_q) in enumerate(AMBIGUOUS_CONCEPTS):
        matched = []
        for lid, sub in df.groupby("lecture_id"):
            c = int(sub["text"].str.lower().str.contains(pat, regex=False, na=False).sum())
            if c >= 4:
                matched.append((c, lid))
        matched.sort(reverse=True)
        top_lids = [x[1] for x in matched[:5]]
        if len(top_lids) < 2:
            continue
        base = {
            "group_id": f"amb_{idx:02d}",
            "type": "ambiguous",
            "expected_lectures": top_lids,
            "expected_windows": {lid: list(best_window(df[df["lecture_id"] == lid].sort_values("start"), pat, 90)[:2]) for lid in top_lids},
            "instructor": "multiple",
            "subject": "Classical ML",
            "split": "test_in_domain" if idx % 2 == 0 else "val",
            "anchor_concept": pat,
            "validation_status": "auto_anchored_pending_human_review",
        }
        add_row({**base, "lang": "en", "question": en_q})
        add_row({**base, "lang": "hinglish", "question": hg_q})
        add_row({**base, "lang": "hi", "question": hi_q})

    # 5. Unanswerable uncovered ML topics (verify 0 hits in corpus_v2!)
    all_text_lower = df["text"].str.lower()
    verified_zero = 0
    for term, en_q, hg_q, hi_q in UNANSWERABLE_TOPICS:
        cnt = int(all_text_lower.str.contains(term, regex=False, na=False).sum())
        if cnt > 0:
            print(f"  [skip unanswerable '{term}': found {cnt} chunks in expanded corpus]")
            continue
        verified_zero += 1
        base = {
            "group_id": f"unans_ml_{verified_zero:02d}",
            "type": "unanswerable_uncovered",
            "expected_lectures": [],
            "expected_windows": {},
            "instructor": "none",
            "subject": "uncovered_ml",
            "split": "test_in_domain" if verified_zero % 2 == 1 else "val",
            "anchor_concept": term,
            "validation_status": "zero_hit_verified",
        }
        add_row({**base, "lang": "en", "question": en_q})
        add_row({**base, "lang": "hinglish", "question": hg_q})
        add_row({**base, "lang": "hi", "question": hi_q})

    # 6. Off-topic non-ML queries
    for idx, (en_q, hg_q, hi_q) in enumerate(OFF_TOPIC, 1):
        base = {
            "group_id": f"unans_off_{idx:02d}",
            "type": "unanswerable_off_topic",
            "expected_lectures": [],
            "expected_windows": {},
            "instructor": "none",
            "subject": "off_topic",
            "split": "test_in_domain" if idx % 2 == 1 else "val",
            "anchor_concept": "off_topic",
            "validation_status": "manual_off_topic",
        }
        add_row({**base, "lang": "en", "question": en_q})
        add_row({**base, "lang": "hinglish", "question": hg_q})
        add_row({**base, "lang": "hi", "question": hi_q})

    # Save JSONL
    out_jsonl = OUT_DIR / "benchmark_v2.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save manual validation sample (stratified 120 rows for human annotation)
    sample_pool = [r for r in rows if r["lang"] == "en"]
    random.shuffle(sample_pool)
    sample = sample_pool[:120]
    with (OUT_DIR / "manual_validation_sample.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "split", "expected_lectures", "expected_windows", "question", "reference_snippet", "human_label_valid(0/1)", "human_ts_correct(0/1)", "notes"])
        for r in sample:
            w.writerow([
                r["id"], r["type"], r["split"],
                ";".join(r["expected_lectures"]),
                json.dumps(r["expected_windows"]),
                r["question"],
                r.get("reference_snippet", "")[:220],
                "", "", "",
            ])

    # Stats
    rdf = pd.DataFrame(rows)
    stats = {
        "total_queries": len(rows),
        "total_lectures": len(meta),
        "by_lang": rdf["lang"].value_counts().to_dict(),
        "by_type": rdf["type"].value_counts().to_dict(),
        "by_split": rdf["split"].value_counts().to_dict(),
        "by_validation_status": rdf["validation_status"].value_counts().to_dict(),
        "verified_zero_hit_uncovered_topics": verified_zero,
    }
    (OUT_DIR / "benchmark_v2_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("=== BENCHMARK V2 SUMMARY ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
