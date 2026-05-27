import sys
from pathlib import Path
import time
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from kafka import KafkaProducer

BOOTSTRAP_SERVERS = "localhost:9092"
TOPIC = "transactions"

CSV_PATH = PROJECT_ROOT / "Raw_data/ieee-fraud-detection/train_transaction.csv"

producer = KafkaProducer(
    bootstrap_servers=BOOTSTRAP_SERVERS,
    api_version=(3, 6, 0),
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
)

usecols = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "card1",
    "addr1",
    "P_emaildomain",
]

df = pd.read_csv(CSV_PATH, usecols=usecols)

df = df.sort_values("TransactionDT")

split_index = int(len(df) * 0.8)
stream_df = df.iloc[split_index:].copy()

stream_df.columns = [c.lower() for c in stream_df.columns]

stream_df = stream_df.where(pd.notnull(stream_df), None)

print(f"Loaded rows for streaming: {len(stream_df)}")
print(stream_df.head())

for _, row in stream_df.iterrows():
    event = row.to_dict()

    producer.send(TOPIC, value=event)
    producer.flush()

    print(f"Sent transaction_id={event['transactionid']} card1={event['card1']} amount={event['transactionamt']} label={event['isfraud']}")

    time.sleep(0.2)