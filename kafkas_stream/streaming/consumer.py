import json
from collections import defaultdict,deque
from kafka import KafkaConsumer
import redis



BOOTSTRAP_SERVICES = "localhost:9092"
TOPIC = "transactions"

WINDOW_SECONDS = 300 # 5 min

dict_made_by_library = defaultdict(deque)
# {[(303,222.43)]}

consumer = KafkaConsumer(
    TOPIC,
    bootstrap_servers = BOOTSTRAP_SERVICES,
    auto_offset_reset = "earliest",
    api_version=(3, 6, 0),
    enable_auto_commit = True,
    group_id = "online-feature-consumer",
    value_deserializer = lambda x: json.loads(x.decode("utf-8")),
)

redis_client = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True
        )

print("Online feature consumer started......")

for message in consumer :
    event = message.value


    entity_id = str(event["card1"])
    txn_time = int(event["transactiondt"])
    amount = float(event["transactionamt"])

    train_boxes = dict_made_by_library[entity_id]

    train_boxes.append((txn_time,amount))

    cutoff_time = txn_time - WINDOW_SECONDS

    while train_boxes and train_boxes[0][0] < cutoff_time:
        train_boxes.popleft()

    amount = [x[1] for x in train_boxes]

    redis_key = f"features:{entity_id}"

    features = {
        "entity_id" : entity_id,
        "txn_count_5min" : len(train_boxes),
        "amount_sum_5min" : sum(amount),
        "avg_amount_5min" : sum(amount)/len(amount),
        "max_amount_5min" : max(amount),
        "last_transaction_time": txn_time,
    }

    redis_client.hset(
        redis_key,
        mapping={
        "txn_count_5min" : features["txn_count_5min"],
        "amount_sum_5min" : features["amount_sum_5min"],
        "avg_amount_5min" : features["avg_amount_5min"],
        "max_amount_5min" : features["max_amount_5min"],
        "last_transaction_time": features["last_transaction_time"],
        }
    )

    print(f"Stored {redis_key}: {features}", flush=True)



