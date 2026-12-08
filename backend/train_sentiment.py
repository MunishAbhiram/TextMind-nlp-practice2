"""Retrain TEXTMIND sentiment model from a CSV with columns: text,label.
Labels must be positive, negative, or neutral.
Usage: python train_sentiment.py [path-to-csv]
"""
from pathlib import Path
import sys, json
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
BASE=Path(__file__).resolve().parent
source=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else BASE/'../training_data/sentiment_training_data.csv'
df=pd.read_csv(source).dropna(subset=['text','label'])
df['label']=df['label'].str.lower().str.strip()
allowed={'positive','negative','neutral'}
if not set(df.label).issubset(allowed): raise ValueError(f'Labels must be in {allowed}')
Xtr,Xte,ytr,yte=train_test_split(df.text.astype(str),df.label,test_size=.2,random_state=42,stratify=df.label)
pipe=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True,strip_accents='unicode')),('classifier',LogisticRegression(max_iter=1200,class_weight='balanced',random_state=42))])
pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
joblib.dump(pipe,BASE/'sentiment_model.joblib',compress=3)
report={'examples':len(df),'accuracy':accuracy_score(yte,pred),'classification_report':classification_report(yte,pred,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(yte,pred,labels=['negative','neutral','positive']).tolist()}
(BASE/'training_metrics.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
print('Saved:',BASE/'sentiment_model.joblib')
