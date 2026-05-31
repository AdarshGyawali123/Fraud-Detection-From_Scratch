import json 
from pathlib import Path
from unittest import result

from aiohttp import payload
from sqlalchemy import schema

def load_schema(schema_path: str):
    schema_file = Path(schema_path)


    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")
    with open(schema_file, "r") as f:
        schema = json.load(f)       
        return schema
    


def get_expected_columns(schema: dict):
    return [field["name"] for field in schema["fields"]]

def check_missing_columns(payload:list , columns : list):
    payload_columns = set(payload.keys())
    missing_cloumns = [col for col in columns if col not in payload_columns]
    # print(f"Payload columns: {payload_columns}")
    # print(f"Missing columns: {missing_cloumns}")

    return missing_cloumns


def check_extra_columns(payload:list , columns :list):
    payload_columns = set(payload.keys())
    extra_columns = [col for col in payload_columns if col not in columns]
    # print(f"Extra columns: {extra_columns}")
    return extra_columns





def spark_type_mapping(type_str):
    if isinstance(type_str,dict):
        return type_str.get("typeName")
    return type_str


def check_data_type(payload: dict, field_schema: dict):
    column_name = field_schema["name"]
    expected_type = spark_type_mapping(field_schema["type"])

    if column_name not in payload:
        return True

    value = payload[column_name]

    if value is None:
        return True

    if expected_type in ["double", "float"]:
        return isinstance(value, (float, int)) and not isinstance(value, bool)

    if expected_type in ["integer", "long"]:
        return isinstance(value, int) and not isinstance(value, bool)

    if expected_type == "string":
        return isinstance(value, str)

    if expected_type == "boolean":
        return isinstance(value, bool)

    if expected_type == "timestamp":
        return isinstance(value, str)

    return True


def check_type_errors(payload: dict, schema: dict):
    type_errors = []

    for field in schema["fields"]:
        column_name = field["name"]
        expected_type = spark_type_mapping(field["type"])

        if column_name not in payload:
            continue

        if not check_data_type(payload, field):
            type_errors.append(
                f"expected_from_schema: {column_name} should be of type "
                f"{expected_type} but got {type(payload[column_name]).__name__}"
            )

    return type_errors




def validate_schema(payload: dict, schema: dict, expected_columns: list):
    missing_columns = check_missing_columns(payload, expected_columns)
    extra_columns = check_extra_columns(payload, expected_columns)
    type_errors = check_type_errors(payload, schema)

    is_valid = (
        len(missing_columns) == 0
        and len(extra_columns) == 0
        and len(type_errors) == 0
    )

    return {
        "is_valid": is_valid,
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "type_errors": type_errors,
    }

