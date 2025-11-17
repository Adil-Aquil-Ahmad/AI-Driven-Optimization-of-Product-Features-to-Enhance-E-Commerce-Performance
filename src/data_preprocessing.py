import os
import pickle
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

DATA_PATH = "./data/Dataset.csv"
OUT_DIR = "./models"
os.makedirs(OUT_DIR, exist_ok=True)

print("Loading:", DATA_PATH)
df = pd.read_csv(DATA_PATH)
print("Raw shape:", df.shape)
print("Columns:", df.columns.tolist())

cols_lower = {c.lower(): c for c in df.columns}
mapping = {}
def find_col(variants):
    for v in variants:
        if v in cols_lower:
            return cols_lower[v]
    return None

std_map = {
    'event_time': ['event_time','timestamp','time','eventtime','event_time_utc'],
    'event_type': ['event_type','event','type','eventtype'],
    'product_id': ['product_id','productid','product','item_id','itemid'],
    'category_id': ['category_id','categoryid'],
    'category_code': ['category_code','category'],
    'brand': ['brand','brand_name'],
    'price': ['price','amount','cost'],
    'user_id': ['user_id','userid','user'],
    'user_session': ['user_session','session_id','sessionid','session']
}

for std, variants in std_map.items():
    found = find_col(variants)
    if found:
        mapping[found] = std

df = df.rename(columns=mapping)
for col in std_map.keys():
    if col not in df.columns:
        df[col] = None

df['event_time'] = pd.to_datetime(df['event_time'], errors='coerce', utc=True)
df = df.dropna(subset=['user_id','event_time']).reset_index(drop=True)
df['event_type'] = df['event_type'].astype(str).str.lower().str.strip()
df['product_id'] = df['product_id'].astype(str)
df['user_id'] = df['user_id'].astype(str)
df['user_session'] = df['user_session'].astype(str)
df = df.sort_values('event_time').reset_index(drop=True)

weight_map = {'view': 1.0, 'cart': 3.0, 'remove_from_cart': -1.0, 'purchase': 5.0}
df['event_weight'] = df['event_type'].map(weight_map).fillna(0.0)

interaction = (
    df.dropna(subset=['product_id'])
      .groupby(['user_id', 'product_id'])['event_weight']
      .sum()
      .reset_index()
)
interaction['event_weight'] = interaction['event_weight'].clip(lower=0.0)

unique_users = interaction['user_id'].unique().tolist()
unique_products = interaction['product_id'].unique().tolist()
user2idx = {u: i for i, u in enumerate(unique_users)}
prod2idx = {p: i for i, p in enumerate(unique_products)}

rows = interaction['user_id'].map(user2idx).to_numpy()
cols = interaction['product_id'].map(prod2idx).to_numpy()
data_vals = interaction['event_weight'].to_numpy()

user_item_mat = csr_matrix((data_vals, (rows, cols)), shape=(len(unique_users), len(unique_products)))
print("User-item matrix:", user_item_mat.shape, "nnz:", user_item_mat.nnz)

df_sorted = df.sort_values('event_time').reset_index(drop=True)
split_idx = int(0.8 * len(df_sorted))
train_df = df_sorted.iloc[:split_idx].copy()
test_df = df_sorted.iloc[split_idx:].copy()
test_cutoff = train_df['event_time'].max()
print("Train events:", len(train_df), "Test events:", len(test_df), "Cutoff:", test_cutoff.date())

test_purchases = test_df[test_df['event_type'] == 'purchase'].dropna(subset=['product_id'])
test_user_purchases = test_purchases.groupby('user_id')['product_id'].apply(list).to_dict()

train_inter = (
    train_df.dropna(subset=['product_id'])
            .groupby(['user_id','product_id'])['event_weight']
            .sum()
            .reset_index()
)
train_inter['event_weight'] = train_inter['event_weight'].clip(lower=0.0)

train_users = train_inter['user_id'].unique().tolist()
train_products = train_inter['product_id'].unique().tolist()
train_user2idx = {u:i for i,u in enumerate(train_users)}
train_prod2idx = {p:i for i,p in enumerate(train_products)}

rows = train_inter['user_id'].map(train_user2idx).to_numpy()
cols = train_inter['product_id'].map(train_prod2idx).to_numpy()
data_vals = train_inter['event_weight'].to_numpy()
train_mat = csr_matrix((data_vals, (rows, cols)), shape=(len(train_users), len(train_products)))
print("Train matrix:", train_mat.shape, "nnz:", train_mat.nnz)

if train_mat.shape[0] > 0 and train_mat.shape[1] > 0 and min(train_mat.shape) >= 2:
    latent_dim = min(64, min(train_mat.shape)-1)
    svd = TruncatedSVD(n_components=latent_dim, random_state=7)
    user_factors = svd.fit_transform(train_mat)
    item_factors = svd.components_.T
    print("Latent dims:", latent_dim)

    with open(os.path.join(OUT_DIR, "svd_factors.pkl"), "wb") as f:
        pickle.dump({'user2idx':train_user2idx, 'prod2idx':train_prod2idx, 'user_factors':user_factors, 'item_factors':item_factors, 'svd':svd}, f)
else:
    print("Not enough data for SVD. Skipping collaborative filtering.")
    user_factors = None
    item_factors = None
    svd = None

def recommend_for_user(user_id, topk=10):
    if user_factors is None or user_id not in train_user2idx:
        if len(train_products) == 0:
            return []
        pop_scores = {}
        for i, prod in enumerate(train_products):
            if prod in train_prod2idx:
                pidx = train_prod2idx[prod]
                pop_scores[prod] = train_mat[:, pidx].sum()
        sorted_prods = sorted(pop_scores.items(), key=lambda x: x[1], reverse=True)
        return [prod for prod, score in sorted_prods[:topk]]

    uidx = train_user2idx[user_id]
    uvec = user_factors[uidx]
    scores = item_factors.dot(uvec)
    top_idx = np.argsort(-scores)[:topk]
    return [train_products[i] for i in top_idx]

def recall_at_k(k=5):
    hits = 0
    total = 0
    for user, true_prods in test_user_purchases.items():
        recs = recommend_for_user(user, topk=k)
        if len(recs) == 0:
            continue
        total += 1
        if any(p in recs for p in true_prods):
            hits += 1
    return (hits / total) if total>0 else float('nan')

for k in [5,10,20]:
    print(f"Recall@{k}:", recall_at_k(k))

sample_users = train_users[:200]
sample_recs = {u: recommend_for_user(u, topk=10) for u in sample_users}
pd.DataFrame.from_dict(sample_recs, orient='index').to_csv(os.path.join(OUT_DIR,'sample_recommendations.csv'))

sess_events = df.dropna(subset=['product_id']).copy()
sess_events['is_purchase_in_session'] = sess_events.groupby(['user_id','user_session','product_id'])['event_type'].transform(lambda s: (s=='purchase').any()).astype(int)

sess_first = sess_events.sort_values('event_time').groupby(['user_id','user_session','product_id']).first().reset_index()

y = sess_first['is_purchase_in_session'].values

user_stats = train_df.groupby('user_id').agg(
    user_total_events=('event_type','count'),
    user_views=('event_type', lambda s: (s=='view').sum()),
    user_carts=('event_type', lambda s: (s=='cart').sum()),
    user_purchases=('event_type', lambda s: (s=='purchase').sum()),
    user_sessions=('user_session','nunique')
).fillna(0)
user_stats['user_conversion_rate'] = user_stats['user_purchases'] / (user_stats['user_sessions'].replace(0,1))

prod_stats = train_df.dropna(subset=['product_id']).groupby('product_id').agg(
    prod_views=('event_type', lambda s: (s=='view').sum()),
    prod_carts=('event_type', lambda s: (s=='cart').sum()),
    prod_purchases=('event_type', lambda s: (s=='purchase').sum()),
    avg_price=('price','mean')
).fillna(0)
prod_stats['prod_conversion_rate'] = prod_stats['prod_purchases'] / (prod_stats['prod_views'].replace(0,1))

X = sess_first[['user_id','product_id','user_session','event_time','event_type']].copy()
X = X.merge(user_stats, how='left', left_on='user_id', right_index=True)
X = X.merge(prod_stats, how='left', left_on='product_id', right_index=True)
X['time_of_day'] = X['event_time'].dt.hour.fillna(0).astype(int)
X['day_of_week'] = X['event_time'].dt.weekday.fillna(0).astype(int)

prior = train_df.dropna(subset=['product_id'])
prior_up = prior.groupby(['user_id','product_id']).size().reset_index(name='user_prod_history')
X = X.merge(prior_up, how='left', on=['user_id','product_id'])
X['user_prod_history'] = X['user_prod_history'].fillna(0)

num_cols = ['user_total_events','user_views','user_carts','user_purchases','user_sessions','user_conversion_rate',
            'prod_views','prod_carts','prod_purchases','avg_price','prod_conversion_rate','user_prod_history',
            'time_of_day','day_of_week']
for c in num_cols:
    if c not in X.columns:
        X[c] = 0.0
X[num_cols] = X[num_cols].fillna(0.0)

print("Classifier dataset:", X.shape, "Positive rate:", y.mean())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X[num_cols])

X['event_time'] = pd.to_datetime(X['event_time'], utc=True)
train_mask = X['event_time'] <= test_cutoff
if train_mask.sum() > 100 and (~train_mask).sum() > 50:
    X_train = X_scaled[train_mask.values]
    y_train = y[train_mask.values]
    X_test = X_scaled[~train_mask.values]
    y_test = y[~train_mask.values]
else:
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=7, stratify=y if y.sum()>0 else None)

print("Train/Test sizes:", X_train.shape, X_test.shape)

clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=7, n_jobs=2)
clf.fit(X_train, y_train)
y_prob = clf.predict_proba(X_test)[:,1]
y_pred = clf.predict(X_test)

auc = roc_auc_score(y_test, y_prob) if len(set(y_test))>1 else float('nan')
acc = accuracy_score(y_test, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
print(f"Classifier AUC: {auc:.4f}, Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}")

with open(os.path.join(OUT_DIR, 'rf_classifier.pkl'), 'wb') as f:
    pickle.dump({'clf':clf, 'scaler':scaler, 'feature_cols':num_cols}, f)

interaction.head(200).to_csv(os.path.join(OUT_DIR, 'interaction_sample.csv'), index=False)
pd.DataFrame.from_dict(sample_recs, orient='index').to_csv(os.path.join(OUT_DIR,'sample_recommendations.csv'))

print("Saved outputs in", OUT_DIR)
