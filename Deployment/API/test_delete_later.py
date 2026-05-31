from schema import (
    load_schema,
    get_expected_columns,
    validate_schema,
)




def test_schema_validation():
    loaded_schema = load_schema("Deployment/API/schema.json")

    expected_columns = get_expected_columns(loaded_schema)

    payload = {
    "transactiondt": 1234567890,
    "transactionamt": 100.0,
    "productcd": "W",

    "card1": 1234,
    "card2": 567.0,
    "card3": 890.0,
    "card4": "visa",
    "card5": 345.0,
    "card6": "debit",

    "addr1": 315.0,
    "addr2": 87.0,

    "dist1": 10.0,
    "dist2": 0.0,

    "c1": 1.0,
    "c2": 2.0,
    "c3": 3.0,
    "c4": 4.0,
    "c5": 5.0,
    "c6": 6.0,
    "c7": 7.0,
    "c8": 8.0,
    "c9": 9.0,
    "c10": 10.0,
    "c11": 11.0,
    "c12": 12.0,
    "c13": 13.0,
    "c14": 14.0,
    "c15": 15.0,
    "c16": 16.0,
    "c17": 17.0,
    "c18": 18.0,
    "c19": 19.0,
    "c20": 20.0,
    "c21": 21.0,
    "c22": 22.0,
    "c23": 23.0,
    "c24": 24.0,
    "c25": 25.0,

    "transactiondt_utc": "2026-05-30T12:00:00"
}
    

    validation_result = validate_schema(
        payload=payload,
        schema=loaded_schema,
        expected_columns=expected_columns,
    )

    return validation_result


result = test_schema_validation()
print(result)