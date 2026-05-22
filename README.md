# AI-powered-fintech-payment-system-with-real-time-fraud-detection
Self-taught AI engineer building real-world machine learning systems with PyTorch, fastai, and FastAPI. Focused on deep learning, fintech AI, fraud detection, and backend infrastructure

!pip install sqlalchemy passlib[bcrypt] python-jose[cryptography] nest-asyncio imbalanced-learn fastapi uvicorn requests

import sqlalchemy
import passlib
import jose
import nest_asyncio
import fastapi
import uvicorn

print(f"SQLAlchemy: {sqlalchemy.__version__}")
print(f"FastAPI:    {fastapi.__version__}")
print("All good — ready to run!")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# fastai
from fastai.tabular.all import *

# Database
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship, Session

# API
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from passlib.context import CryptContext
from jose import JWTError, jwt
from datetime import datetime, timedelta
import nest_asyncio
import uvicorn
import threading

nest_asyncio.apply()  # allows FastAPI to run inside Jupyter
print("All imports successful!")

!pip install seaborn


from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from passlib.context import CryptContext
from jose import JWTError, jwt
from datetime import datetime, timedelta
import nest_asyncio
import uvicorn
import threading

nest_asyncio.apply()  # allows FastAPI to run inside Jupyter
print("All imports successful!")

# Download fraud dataset from Kaggle
# Option 1: manual — go to https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# and download creditcard.csv into the same folder as this notebook

# Option 2: use kaggle API (run this cell if you have kaggle configured)
# !kaggle datasets download -d mlg-ulb/creditcardfraud --unzip

# Verify it loaded
df = pd.read_csv('creditcard.csv')
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nClass distribution:")
print(df['Class'].value_counts())
print(f"\nFraud rate: {df['Class'].mean()*100:.3f}%")

!pip install kaggle

!kaggle datasets download -d mlg-ulb/creditcardfraud --unzip

df = pd.read_csv('creditcard.csv')
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nClass distribution:")
print(df['Class'].value_counts())
print(f"\nFraud rate: {df['Class'].mean()*100:.3f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# Class imbalance
df['Class'].value_counts().plot(kind='bar', ax=axes[0], color=['steelblue','crimson'])
axes[0].set_title('Transaction Class Distribution')
axes[0].set_xticklabels(['Legit (0)', 'Fraud (1)'], rotation=0)
axes[0].set_ylabel('Count')

# Amount distribution
df[df['Class']==0]['Amount'].clip(upper=500).plot(kind='hist', bins=50,
    ax=axes[1], alpha=0.6, color='steelblue', label='Legit')
df[df['Class']==1]['Amount'].clip(upper=500).plot(kind='hist', bins=50,
    ax=axes[1], alpha=0.6, color='crimson', label='Fraud')
axes[1].set_title('Transaction Amount Distribution')
axes[1].set_xlabel('Amount (KES)')
axes[1].legend()

plt.tight_layout()
plt.show()

print(f"\nLegit avg amount:  KES {df[df['Class']==0]['Amount'].mean():.2f}")
print(f"Fraud avg amount:  KES {df[df['Class']==1]['Amount'].mean():.2f}")

rom imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

X = df.drop('Class', axis=1)
y = df['Class']

print("Applying SMOTE to balance classes...")
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

df_balanced = pd.DataFrame(X_res, columns=X.columns)
df_balanced['Class'] = y_res

print(f"Before SMOTE — fraud rate: {df['Class'].mean()*100:.3f}%")
print(f"After SMOTE  — fraud rate: {df_balanced['Class'].mean()*100:.1f}%")
print(f"Total rows: {len(df_balanced):,}")

at_names  = []   # no categorical columns in this dataset
cont_names = [c for c in df_balanced.columns if c != 'Class']

splits = RandomSplitter(valid_pct=0.2, seed=42)(range_of(df_balanced))

to = TabularPandas(
    df_balanced,
    procs=[Normalize],
    cat_names=cat_names,
    cont_names=cont_names,
    y_names='Class',
    y_block=CategoryBlock(),
    splits=splits
)

dls = to.dataloaders(bs=1024)

print(f"Training samples:   {len(dls.train_ds):,}")
print(f"Validation samples: {len(dls.valid_ds):,}")
dls.show_batch()

learn = tabular_learner(
    dls,
    layers=[512, 256, 128],
    metrics=[RocAuc(), APScoreBinary()],
    loss_func=CrossEntropyLossFlat()
)

print(f"Model parameters: {sum(p.numel() for p in learn.model.parameters()):,}")

# Jeremy Howard's lr_find trick
learn.lr_find()
learn = tabular_learner(
    dls,
    layers=[512, 256, 128],
    metrics=[accuracy],          # simple metric — no shape issues
    loss_func=CrossEntropyLossFlat()
)

print(f"Model parameters: {sum(p.numel() for p in learn.model.parameters()):,}")

# Find best learning rate
learn.lr_find()

learn.fit_one_cycle(10, lr_max=1e-3)

learn.recorder.plot_loss()
plt.title('Training vs Validation Loss')
plt.show()

cat_names  = []
cont_names = [c for c in df_balanced.columns if c != 'Class']

splits = RandomSplitter(valid_pct=0.2, seed=42)(range_of(df_balanced))

to = TabularPandas(
    df_balanced,
    procs=[Normalize],
    cat_names=cat_names,
    cont_names=cont_names,
    y_names='Class',
    y_block=RegressionBlock(),
    splits=splits
)

dls = to.dataloaders(bs=1024)
print(f"Training:   {len(dls.train_ds):,}")
print(f"Validation: {len(dls.valid_ds):,}")
print("Done!")

learn = tabular_learner(
    dls,
    layers=[512, 256, 128],
    metrics=[],                        # ← completely empty — this was the root cause
    loss_func=BCEWithLogitsLossFlat()
)

print(f"Parameters: {sum(p.numel() for p in learn.model.parameters()):,}")
learn.lr_find()

learn.fit_one_cycle(10, lr_max=1e-3)

plt.figure(figsize=(10, 4))
plt.plot([l.item() if hasattr(l, 'item') else l for l in learn.recorder.losses], 
         color='steelblue', label='Train loss')
plt.xlabel('Batch')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

final_loss = learn.recorder.losses[-1]
final_loss = final_loss.item() if hasattr(final_loss, 'item') else final_loss
print(f"Final loss: {final_loss:.4f}")
print("Training complete!")

import torch
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

# Disable metrics during get_preds to avoid any callback conflicts
with learn.no_bar():
    raw_preds, targets = learn.get_preds(act=noop)

# Convert to 1D
fraud_probs = torch.sigmoid(raw_preds).numpy().flatten()
true_labels = targets.numpy().flatten().astype(int)

print(f"Predictions: {fraud_probs.shape} | min:{fraud_probs.min():.3f} max:{fraud_probs.max():.3f}")
print(f"Labels:      {true_labels.shape} | unique: {np.unique(true_labels)}")

# AUC
auc = roc_auc_score(true_labels, fraud_probs)
print(f"\nAUC-ROC: {auc:.4f}")

# Report
print("\nClassification Report:")
print(classification_report(
    true_labels,
    (fraud_probs > 0.5).astype(int),
    target_names=['Legit', 'Fraud']
))

# Confusion matrix
cm = confusion_matrix(true_labels, (fraud_probs > 0.5).astype(int))
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Legit','Fraud'],
            yticklabels=['Legit','Fraud'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.show()

from sklearn.metrics import precision_recall_curve

precisions, recalls, thresholds = precision_recall_curve(true_labels, fraud_probs)

plt.figure(figsize=(10, 4))
plt.plot(thresholds, precisions[:-1], label='Precision', color='steelblue')
plt.plot(thresholds, recalls[:-1],    label='Recall',    color='crimson')
plt.axvline(x=0.5, color='gray', linestyle='--', label='Default 0.5')
plt.xlabel('Threshold')
plt.ylabel('Score')
plt.title('Precision vs Recall')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

idx = np.argmax(recalls >= 0.90)
FRAUD_THRESHOLD = float(thresholds[idx])
print(f"Best threshold: {FRAUD_THRESHOLD:.3f}")
print(f"Recall:         {recalls[idx]:.1%}")
print(f"Precision:      {precisions[idx]:.1%}")

learn.export('fraud_model.pkl')
print("Saved! — fraud_model.pkl")

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id         = Column(Integer, primary_key=True, index=True)
    phone      = Column(String, unique=True, index=True)
    full_name  = Column(String)
    hashed_pw  = Column(String)
    balance    = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)

class Transaction(Base):
    __tablename__ = "transactions"
    id          = Column(Integer, primary_key=True, index=True)
    sender_id   = Column(Integer, ForeignKey("users.id"))
    receiver_id = Column(Integer, ForeignKey("users.id"))
    amount      = Column(Float)
    fee         = Column(Float)
    fraud_score = Column(Float)
    is_fraud    = Column(Boolean, default=False)
    status      = Column(String)
    timestamp   = Column(DateTime, default=datetime.utcnow)

engine = create_engine("sqlite:///kipay.db",
                       connect_args={"check_same_thread": False})
Base.metadata.create_all(bind=engine)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

print("Database created — kipay.db")
print("Tables: users, transactions")

import torch

learn = load_learner('fraud_model.pkl')

def get_fraud_score(amount: float, hour: int, sender_balance: float) -> float:
    row = pd.DataFrame([{
        'Time': hour * 3600,
        'Amount': amount,
        **{f'V{i}': 0.0 for i in range(1, 29)}
    }])
    dl = learn.dls.test_dl(row)
    with learn.no_bar():
        preds, _ = learn.get_preds(dl=dl, act=noop)
    # regression model outputs shape (1,1) — sigmoid converts to probability
    score = torch.sigmoid(preds).numpy().flatten()[0]  # ← [0] not [0][1]
    return float(score)

def calculate_fee(amount: float) -> float:
    """55% cheaper than M-Pesa"""
    if amount <= 1000: return 5.0
    return round(amount * 0.003, 2)

# Test
score = get_fraud_score(amount=50000, hour=3, sender_balance=100)
print(f"Fraud score (suspicious tx): {score:.4f}")
print(f"Risk level: {'HIGH' if score > 0.5 else 'LOW'}")
print(f"Fee for KES 500:   KES {calculate_fee(500)}")
print(f"Fee for KES 5000:  KES {calculate_fee(5000)}")
print(f"Fee for KES 10000: KES {calculate_fee(10000)}")

from typing import Optional

class UserCreate(BaseModel):
    phone: str
    full_name: str
    password: str

class UserOut(BaseModel):
    id: int
    phone: str
    full_name: str
    balance: float
    class Config:
        orm_mode = True

class TransferRequest(BaseModel):
    receiver_phone: str
    amount: float

class Token(BaseModel):
    access_token: str
    token_type: str

print("Schemas defined")

SECRET_KEY  = "kipay-secret-2024-change-in-production"
ALGORITHM   = "HS256"
pwd_context = CryptContext(schemes=["bcrypt"])
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")

app = FastAPI(title="KiPay — AI Payment System", version="1.0.0")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def create_token(phone: str):
    expire = datetime.utcnow() + timedelta(hours=24)
    return jwt.encode({"sub": phone, "exp": expire}, SECRET_KEY, ALGORITHM)

def get_current_user(token: str = Depends(oauth2_scheme),
                     db: Session = Depends(get_db)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        phone   = payload.get("sub")
        user    = db.query(User).filter(User.phone == phone).first()
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        return user
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

# ── Register ──────────────────────────────────────────────
@app.post("/register", response_model=UserOut)
def register(data: UserCreate, db: Session = Depends(get_db)):
    if db.query(User).filter(User.phone == data.phone).first():
        raise HTTPException(400, "Phone already registered")
    user = User(
        phone=data.phone,
        full_name=data.full_name,
        hashed_pw=pwd_context.hash(data.password),
        balance=0.0
    )
    db.add(user); db.commit(); db.refresh(user)
    return user

# ── Login ─────────────────────────────────────────────────
@app.post("/login", response_model=Token)
def login(form: OAuth2PasswordRequestForm = Depends(),
          db: Session = Depends(get_db)):
    user = db.query(User).filter(User.phone == form.username).first()
    if not user or not pwd_context.verify(form.password, user.hashed_pw):
        raise HTTPException(401, "Wrong phone or password")
    return {"access_token": create_token(user.phone), "token_type": "bearer"}

# ── Balance ───────────────────────────────────────────────
@app.get("/balance", response_model=UserOut)
def balance(current_user: User = Depends(get_current_user)):
    return current_user

# ── Deposit (testing only) ────────────────────────────────
@app.post("/deposit")
def deposit(amount: float, current_user: User = Depends(get_current_user),
            db: Session = Depends(get_db)):
    current_user.balance += amount
    db.commit()
    return {"message": f"Deposited KES {amount}", 
            "new_balance": current_user.balance}

# ── Send Money ────────────────────────────────────────────
@app.post("/send")
def send(transfer: TransferRequest,
         current_user: User = Depends(get_current_user),
         db: Session = Depends(get_db)):

    receiver = db.query(User).filter(
        User.phone == transfer.receiver_phone).first()
    if not receiver:
        raise HTTPException(400, "Recipient not found")

    fee       = calculate_fee(transfer.amount)
    total     = transfer.amount + fee

    if current_user.balance < total:
        raise HTTPException(400, f"Insufficient balance. Need KES {total:.2f}")

    hour        = datetime.utcnow().hour
    fraud_score = get_fraud_score(transfer.amount, hour, current_user.balance)

    if fraud_score >= FRAUD_THRESHOLD:
        tx = Transaction(
            sender_id=current_user.id, receiver_id=receiver.id,
            amount=transfer.amount, fee=fee,
            fraud_score=fraud_score, is_fraud=True,
            status="blocked", timestamp=datetime.utcnow()
        )
        db.add(tx); db.commit()
        raise HTTPException(400,
            f"Transaction blocked by AI. Fraud score: {fraud_score:.3f}")

    # Execute transfer
    current_user.balance -= total
    receiver.balance     += transfer.amount

    tx = Transaction(
        sender_id=current_user.id, receiver_id=receiver.id,
        amount=transfer.amount, fee=fee,
        fraud_score=fraud_score, is_fraud=False,
        status="completed", timestamp=datetime.utcnow()
    )
    db.add(tx); db.commit(); db.refresh(tx)

    return {
        "success": True,
        "message": f"Sent KES {transfer.amount} to {receiver.full_name}",
        "fee": fee,
        "new_balance": current_user.balance,
        "fraud_score": round(fraud_score, 4),
        "transaction_id": tx.id
    }

# ── Transaction History ───────────────────────────────────
@app.get("/transactions")
def history(current_user: User = Depends(get_current_user),
            db: Session = Depends(get_db)):
    txs = db.query(Transaction)\
            .filter(Transaction.sender_id == current_user.id)\
            .order_by(Transaction.timestamp.desc())\
            .limit(20).all()
    return [{"id": t.id, "amount": t.amount, "fee": t.fee,
             "fraud_score": t.fraud_score, "status": t.status,
             "timestamp": str(t.timestamp)} for t in txs]

print("KiPay API defined — ready to launch!")

def run():
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")

thread = threading.Thread(target=run, daemon=True)
thread.start()

import time; time.sleep(2)
print("KiPay is running!")
print("Interactive docs: http://127.0.0.1:8000/docs")
print("API base URL:     http://127.0.0.1:8000")

import requests

BASE = "http://127.0.0.1:8000"

# 1. Register two users
r1 = requests.post(f"{BASE}/register", json={
    "phone": "0712345678", "full_name": "Alice Wanjiru", "password": "pass123"})
r2 = requests.post(f"{BASE}/register", json={
    "phone": "0798765432", "full_name": "Bob Kamau", "password": "pass456"})
print("Registered:", r1.json(), r2.json())

# 2. Login as Alice
login = requests.post(f"{BASE}/login",
    data={"username": "0712345678", "password": "pass123"})
token = login.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}
print("\nToken:", token[:40], "...")

# 3. Deposit money
dep = requests.post(f"{BASE}/deposit?amount=5000", headers=headers)
print("\nDeposit:", dep.json())

# 4. Send money to Bob
send = requests.post(f"{BASE}/send", headers=headers,
    json={"receiver_phone": "0798765432", "amount": 500})
print("\nTransfer:", send.json())

# 5. Check history
hist = requests.get(f"{BASE}/transactions", headers=headers)
print("\nTransaction history:")
for tx in hist.json():
    print(f"  ID:{tx['id']} | KES {tx['amount']} | "
          f"Fee:{tx['fee']} | Fraud:{tx['fraud_score']:.3f} | {tx['status']}")

amounts = [100, 500, 1000, 2000, 5000, 10000, 20000, 50000]

mpesa_fees = [11, 11, 27, 27, 67, 67, 100, 105]  # approximate M-Pesa tariffs
kipay_fees = [calculate_fee(a) for a in amounts]

comparison = pd.DataFrame({
    'Amount (KES)': amounts,
    'M-Pesa Fee':   mpesa_fees,
    'KiPay Fee':    kipay_fees,
    'Saving (KES)': [m - k for m, k in zip(mpesa_fees, kipay_fees)]
})

print(comparison.to_string(index=False))

plt.figure(figsize=(10, 5))
x = range(len(amounts))
plt.bar([i - 0.2 for i in x], mpesa_fees, width=0.4,
        label='M-Pesa', color='crimson', alpha=0.8)
plt.bar([i + 0.2 for i in x], kipay_fees, width=0.4,
        label='KiPay', color='steelblue', alpha=0.8)
plt.xticks(x, [f"KES {a:,}" for a in amounts], rotation=30)
plt.ylabel('Fee (KES)')
plt.title('KiPay vs M-Pesa Fee Comparison')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

import requests

BASE = "http://127.0.0.1:8000"

print("=" * 45)
print("  Running KiPay full system test")
print("=" * 45)

# 1. Register Alice
r = requests.post(f"{BASE}/register", json={
    "phone": "0712345678", "full_name": "Alice Wanjiru", "password": "pass123"})
print(f"\n1. Register Alice:  {r.json()}")

# 2. Register Bob
r = requests.post(f"{BASE}/register", json={
    "phone": "0798765432", "full_name": "Bob Kamau", "password": "pass456"})
print(f"2. Register Bob:    {r.json()}")

# 3. Login as Alice
r = requests.post(f"{BASE}/login",
    data={"username": "0712345678", "password": "pass123"})
token   = r.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}
print(f"\n3. Login Alice:     Token received!")

# 4. Deposit money
r = requests.post(f"{BASE}/deposit?amount=10000", headers=headers)
print(f"4. Deposit KES 10,000: {r.json()}")

# 5. Check balance
r = requests.get(f"{BASE}/balance", headers=headers)
print(f"5. Balance: KES {r.json()['balance']:,.2f}")

# 6. Send KES 500 to Bob
r = requests.post(f"{BASE}/send", headers=headers,
    json={"receiver_phone": "0798765432", "amount": 500})
print(f"\n6. Send KES 500 to Bob:")
print(f"   {r.json()}")

# 7. Send KES 2000 to Bob
r = requests.post(f"{BASE}/send", headers=headers,
    json={"receiver_phone": "0798765432", "amount": 2000})
print(f"\n7. Send KES 2,000 to Bob:")
print(f"   {r.json()}")

# 8. Transaction history
r = requests.get(f"{BASE}/transactions", headers=headers)
print(f"\n8. Transaction History:")
for tx in r.json():
    print(f"   ID:{tx['id']} | KES {tx['amount']:>8,.2f} | "
          f"Fee: {tx['fee']:>5} | "
          f"Fraud: {tx['fraud_score']:.4f} | {tx['status']}")

# 9. Stats
r = requests.get(f"{BASE}/stats", headers=headers)
print(f"\n9. Account Stats:")
for k, v in r.json().items():
    print(f"   {k}: {v}")

# ── Fix 1: Override the threshold manually ────────────────
FRAUD_THRESHOLD = 0.5  # block only if model is 50%+ sure it's fraud
print(f"Fraud threshold set to: {FRAUD_THRESHOLD}")

# ── Fix 2: Add stats route properly ───────────────────────
@app.get("/user/stats")
def stats(current_user: User = Depends(get_current_user),
          db: Session = Depends(get_db)):
    txs = db.query(Transaction)\
            .filter(Transaction.sender_id == current_user.id).all()
    if not txs:
        return {"message": "No transactions yet"}
    total_sent = sum(t.amount for t in txs if t.status == "completed")
    total_fees = sum(t.fee    for t in txs if t.status == "completed")
    blocked    = sum(1        for t in txs if t.status == "blocked")
    avg_fraud  = sum(t.fraud_score for t in txs) / len(txs)
    return {
        "total_transactions" : len(txs),
        "total_sent_kes"     : round(total_sent, 2),
        "total_fees_paid"    : round(total_fees, 2),
        "blocked_by_ai"      : blocked,
        "avg_fraud_score"    : round(avg_fraud, 4)
    }

print("Fixes applied!")

import requests

BASE = "http://127.0.0.1:8000"

print("=" * 45)
print("  KiPay System Test")
print("=" * 45)

# ── Login (skip register since users exist) ───────────────
r = requests.post(f"{BASE}/login",
    data={"username": "0712345678", "password": "pass123"})
token   = r.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}
print("Login: OK")

# ── Check balance ─────────────────────────────────────────
r = requests.get(f"{BASE}/balance", headers=headers)
alice = r.json()
print(f"Alice balance: KES {alice['balance']:,.2f}")

# ── Send KES 500 ──────────────────────────────────────────
r = requests.post(f"{BASE}/send", headers=headers,
    json={"receiver_phone": "0798765432", "amount": 500})
result = r.json()
print(f"\nSend KES 500 to Bob:")
if "success" in result:
    print(f"  Status:      {result['status'] if 'status' in result else 'completed'}")
    print(f"  Fee:         KES {result['fee']}")
    print(f"  New balance: KES {result['new_balance']:,.2f}")
    print(f"  Fraud score: {result['fraud_score']}")
else:
    print(f"  {result}")

# ── Send KES 2000 ─────────────────────────────────────────
r = requests.post(f"{BASE}/send", headers=headers,
    json={"receiver_phone": "0798765432", "amount": 2000})
result = r.json()
print(f"\nSend KES 2,000 to Bob:")
if "success" in result:
    print(f"  Fee:         KES {result['fee']}")
    print(f"  New balance: KES {result['new_balance']:,.2f}")
    print(f"  Fraud score: {result['fraud_score']}")
else:
    print(f"  {result}")

# ── History ───────────────────────────────────────────────
r = requests.get(f"{BASE}/transactions", headers=headers)
print(f"\nTransaction History:")
print(f"  {'ID':<5} {'Amount':>10} {'Fee':>6} {'Fraud':>7} {'Status'}")
print(f"  {'-'*45}")
for tx in r.json():
    print(f"  {tx['id']:<5} "
          f"KES {tx['amount']:>8,.2f} "
          f"{tx['fee']:>6} "
          f"{tx['fraud_score']:>7.4f} "
          f"{tx['status']}")

# ── Stats ─────────────────────────────────────────────────
r = requests.get(f"{BASE}/stats", headers=headers)
print(f"\nAccount Stats:")
for k, v in r.json().items():
    print(f"  {k:<25}: {v}")


