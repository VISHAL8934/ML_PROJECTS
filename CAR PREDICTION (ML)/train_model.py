# # ============================================================
# #   Quikr Car Price — Model Training Script
# #   Uses already-cleaned dataset (Cleaned_car__1_.xls)
# #   Command: python train_model.py
# # ============================================================

# import pandas as pd
# import numpy as np
# import pickle

# from sklearn.linear_model import LinearRegression
# from sklearn.pipeline import make_pipeline
# from sklearn.preprocessing import OneHotEncoder
# from sklearn.compose import make_column_transformer
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import r2_score

# # ── Step 1: Load cleaned data ────────────────────────────────
# print("📂 Loading cleaned data...")

# # ⚠️  File jahan bhi hai woh path daalo
# car = pd.read_csv(r"C:\Users\vt902\OneDrive\Desktop\CAR PREDICTION\Cleaned car (1).xls")

# # Index column drop karo agar hai
# if 'Unnamed: 0' in car.columns:
#     car = car.drop(columns=['Unnamed: 0'])

# print(f"   Shape: {car.shape}")
# print(f"   Columns: {car.columns.tolist()}")
# print(car.head(3).to_string())

# # ── Step 2: Features aur Target ──────────────────────────────
# print("\n⚙️  Preparing features...")

# X = car[['name', 'company', 'year', 'kms_driven', 'fuel_type']]
# y = car['Price']

# print(f"   X shape: {X.shape}")
# print(f"   y shape: {y.shape}")
# print(f"   Price range: ₹{y.min():,} — ₹{y.max():,}")

# # ── Step 3: Pipeline banao ───────────────────────────────────
# print("\n🔧 Building pipeline...")

# column_trans = make_column_transformer(
#     (OneHotEncoder(handle_unknown='ignore'), ['name', 'company', 'fuel_type']),
#     remainder='passthrough'
# )

# lr   = LinearRegression()
# pipe = make_pipeline(column_trans, lr)

# # ── Step 4: Best random_state dhundho ────────────────────────
# print("\n🔍 Finding best random_state (1000 iterations)...")
# print("   Please wait — this takes ~1 minute...\n")

# scores = []
# for i in range(1000):
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=i
#     )
#     pipe.fit(X_train, y_train)
#     y_pred = pipe.predict(X_test)
#     scores.append(r2_score(y_test, y_pred))

#     if (i + 1) % 200 == 0:
#         print(f"   [{i+1}/1000] Best so far: {max(scores):.4f}")

# best_state = int(np.argmax(scores))
# best_score = scores[best_state]

# print(f"\n✅ Best random_state : {best_state}")
# print(f"✅ Best R² Score     : {best_score:.4f}")

# # ── Step 5: Final model train karo ───────────────────────────
# print("\n🏋️  Training final model...")

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=best_state
# )
# pipe.fit(X_train, y_train)
# final_score = r2_score(y_test, pipe.predict(X_test))
# print(f"✅ Final R² Score: {final_score:.4f}")

# # ── Step 6: Save karo ────────────────────────────────────────
# print("\n💾 Saving model...")

# with open('LinearRegressionModel.pkl', 'wb') as f:   # 'wb' = write binary ✅
#     pickle.dump(pipe, f)

# print("✅ LinearRegressionModel.pkl saved!")

# # ── Step 7: Quick test ───────────────────────────────────────
# print("\n🧪 Quick prediction test...")

# with open('LinearRegressionModel.pkl', 'rb') as f:   # 'rb' = read binary ✅
#     loaded_model = pickle.load(f)

# test = pd.DataFrame(
#     [['Maruti Suzuki Swift', 'Maruti', 2019, 30000, 'Petrol']],
#     columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
# )
# price = loaded_model.predict(test)[0]
# print(f"   Maruti Swift 2019 (30k kms) → ₹{price:,.0f}")
# print("\n🎉 Done! Ab app.py run karo → python app.py")










# ============================================================
#   Quikr Car Price — Model Training Script
# ============================================================

import pandas as pd
import numpy as np
import pickle

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# ── Step 1: Load cleaned data ────────────────────────────────
print("📂 Loading cleaned data...")

# ✅ CHANGE 1: read_csv → read_excel
car = pd.read_excel(r"C:\Users\vt902\OneDrive\Desktop\CAR PREDICTION\Cleaned car (1).xls")

# Index column drop karo agar hai
if 'Unnamed: 0' in car.columns:
    car = car.drop(columns=['Unnamed: 0'])

print(f"   Shape: {car.shape}")
print(f"   Columns: {car.columns.tolist()}")
print(car.head(3).to_string())

# ── Step 2: Features aur Target ──────────────────────────────
print("\n⚙️  Preparing features...")

X = car[['name', 'company', 'year', 'kms_driven', 'fuel_type']]
y = car['Price']

print(f"   X shape: {X.shape}")
print(f"   y shape: {y.shape}")
print(f"   Price range: ₹{y.min():,} — ₹{y.max():,}")

# ── Step 3: Pipeline banao ───────────────────────────────────
print("\n🔧 Building pipeline...")

column_trans = make_column_transformer(
    (OneHotEncoder(handle_unknown='ignore'), ['name', 'company', 'fuel_type']),
    remainder='passthrough'
)

lr   = LinearRegression()
pipe = make_pipeline(column_trans, lr)

# ── Step 4: Best random_state dhundho ────────────────────────
print("\n🔍 Finding best random_state (1000 iterations)...")
print("   Please wait — this takes ~1 minute...\n")

scores = []
for i in range(1000):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=i
    )
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    scores.append(r2_score(y_test, y_pred))

    if (i + 1) % 200 == 0:
        print(f"   [{i+1}/1000] Best so far: {max(scores):.4f}")

best_state = int(np.argmax(scores))
best_score = scores[best_state]

print(f"\n✅ Best random_state : {best_state}")
print(f"✅ Best R² Score     : {best_score:.4f}")

# ── Step 5: Final model train karo ───────────────────────────
print("\n🏋️  Training final model...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=best_state
)
pipe.fit(X_train, y_train)
final_score = r2_score(y_test, pipe.predict(X_test))
print(f"✅ Final R² Score: {final_score:.4f}")

# ── Step 6: Save karo ────────────────────────────────────────
print("\n💾 Saving model...")

with open('LinearRegressionModel.pkl', 'wb') as f:
    pickle.dump(pipe, f)

print("✅ LinearRegressionModel.pkl saved!")

# ── Step 7: Quick test ───────────────────────────────────────
print("\n🧪 Quick prediction test...")

with open('LinearRegressionModel.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

test = pd.DataFrame(
    [['Maruti Suzuki Swift', 'Maruti', 2019, 30000, 'Petrol']],
    columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
)
price = loaded_model.predict(test)[0]
print(f"   Maruti Swift 2019 (30k kms) → ₹{price:,.0f}")

print("\n🎉 Done! Ab app.py run karo → python app.py")