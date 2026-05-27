import redis

redis_client = redis.Redis(
    host="localhost",
    port = 6379,
    decode_responses= True
)


entity_id = input("Enter your entity_id")
redis_key = f"features:{entity_id}"
features = redis_client.hgetall(redis_key)

if not features:
    print(f"No features found for {redis_key}")
else:
    print(f"Features for {redis_key}:")
    print(features)

