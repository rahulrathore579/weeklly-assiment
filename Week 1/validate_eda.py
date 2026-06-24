import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from scipy.stats import pointbiserialr

# ─── Load ─────────────────────────────────────────────────────────────────────
df = pd.read_csv('ecommerce_500k.csv')
print(f"Shape: {df.shape}")

# ─── PHASE 5: Feature Engineering ─────────────────────────────────────────────
df['order_date']           = pd.to_datetime(df['order_date'])
df['order_month']          = df['order_date'].dt.month
df['order_dayofweek']      = df['order_date'].dt.dayofweek
df['order_quarter']        = df['order_date'].dt.quarter
df['is_weekend']           = (df['order_date'].dt.dayofweek >= 5).astype(int)
df['price_per_unit']       = df['total_amount'] / df['quantity'].clip(lower=1)
df['discount_amount']      = df['product_base_price'] - df['final_price']
df['shipping_ratio']       = df['shipping_cost'] / (df['total_amount'] + 1)
df['log_total_amount']     = np.log1p(df['total_amount'])
df['log_clv']              = np.log1p(df['customer_lifetime_value'].fillna(0))
df['log_shipping']         = np.log1p(df['shipping_cost'].fillna(0))
df['clicks_per_page']      = df['clicks_to_purchase'] / (df['pages_viewed'].clip(lower=1))
df['engagement_score']     = df['session_duration_mins'].fillna(0) * df['pages_viewed'].fillna(0)
# NOTE: return_reason is EXCLUDED — it only exists AFTER the return event (data leakage)
city_freq = df['city'].value_counts(normalize=True).to_dict()
df['city_freq']            = df['city'].map(city_freq)

# ─── Column Groups (NO return_reason) ─────────────────────────────────────────
robust_cols   = ['log_total_amount','log_clv','log_shipping','shipping_ratio','price_per_unit','discount_amount']
standard_cols = ['discount_percentage','quantity','days_to_deliver','rating','num_reviews',
                 'session_duration_mins','pages_viewed','clicks_to_purchase','clicks_per_page',
                 'engagement_score','order_month','order_dayofweek','order_quarter']
minmax_cols   = ['is_first_purchase','is_weekend']   # is_cancelled removed (post-event)
ordinal_col   = ['loyalty_tier']
ordinal_cats  = [['Bronze','Silver','Gold','Platinum']]
ohe_cols      = ['category','shipping_method','payment_method','customer_gender','country']
freq_cols     = ['city_freq']

preprocessor = ColumnTransformer([
    ('robust',   Pipeline([('i', SimpleImputer(strategy='median')),
                           ('s', RobustScaler())]),                          robust_cols),
    ('standard', Pipeline([('i', SimpleImputer(strategy='median')),
                           ('s', StandardScaler())]),                        standard_cols),
    ('minmax',   Pipeline([('i', SimpleImputer(strategy='most_frequent')),
                           ('s', MinMaxScaler())]),                          minmax_cols),
    ('ordinal',  Pipeline([('i', SimpleImputer(strategy='most_frequent')),
                           ('e', OrdinalEncoder(
                               categories=ordinal_cats,
                               handle_unknown='use_encoded_value',
                               unknown_value=-1))]),                         ordinal_col),
    ('ohe',      Pipeline([('i', SimpleImputer(strategy='constant', fill_value='Unknown')),
                           ('e', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]),  ohe_cols),
    ('freq',     'passthrough',                                              freq_cols),
], remainder='drop', n_jobs=-1)

model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier',   RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=20,
        class_weight='balanced', random_state=42, n_jobs=-1))
])

feature_cols = robust_cols + standard_cols + minmax_cols + ordinal_col + ohe_cols + freq_cols
X = df[feature_cols]
y = df['is_returned']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train: {X_train.shape} | Test: {X_test.shape}")
print("Fitting pipeline (no leaky features)...")
model_pipeline.fit(X_train, y_train)

y_pred  = model_pipeline.predict(X_test)
y_proba = model_pipeline.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_proba)

print(f"\nROC-AUC Score (clean, no leakage): {auc:.4f}")
print(classification_report(y_test, y_pred, target_names=['Not Returned', 'Returned']))

# Feature importance
ohe_names = (model_pipeline.named_steps['preprocessor']
             .named_transformers_['ohe']
             .named_steps['e']
             .get_feature_names_out(ohe_cols).tolist())
all_names    = robust_cols + standard_cols + minmax_cols + ordinal_col + ohe_names + freq_cols
importances  = model_pipeline.named_steps['classifier'].feature_importances_

feat_imp = (pd.DataFrame({'Feature': all_names, 'Importance': importances})
              .sort_values('Importance', ascending=False))
print("\nTop 15 Features (leakage-free):")
print(feat_imp.head(15).to_string(index=False))

# Point-biserial
print("\nPoint-Biserial correlation (numeric features vs is_returned):")
pb_rows = []
for col in robust_cols + standard_cols:
    tmp = df[[col, 'is_returned']].dropna()
    r, p = pointbiserialr(tmp['is_returned'], tmp[col])
    pb_rows.append({'Feature': col, 'r': round(r,4), 'p_value': round(p,4),
                    'Significant': 'YES' if p < 0.05 else 'no'})
pb_df = pd.DataFrame(pb_rows).sort_values('r', key=abs, ascending=False)
print(pb_df.to_string(index=False))
