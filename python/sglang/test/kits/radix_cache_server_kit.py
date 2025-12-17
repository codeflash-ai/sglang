import random

import requests


def gen_radix_tree(num_nodes=400, chunk_len=256):
    num0 = num_nodes // 2
    num1 = num_nodes - num0
    base_input_ids = [37] * 117
    # Preallocate nodes for slightly better cache locality (and remove repeated attribute lookups)
    nodes = [{"input_ids": base_input_ids, "decode_len": 217}]
    extend = nodes.append
    randint = random.randint
    choice = random.choice

    # Preallocate the list multiplication for [token_id]*unique_len via a direct construction to avoid slow list concat in inner loop:
    for _ in range(num0):
        parent = choice(nodes)
        parent_ids = parent["input_ids"]
        unique_len = randint(0, chunk_len)
        decode_len = randint(0, chunk_len)
        token_id = randint(0, 32000)
        if unique_len > 0:
            child_input_ids = parent_ids + [token_id] * unique_len
        else:
            child_input_ids = parent_ids
        child = {
            "input_ids": child_input_ids,
            "decode_len": decode_len,
        }
        extend(child)


    while num1 > 0:
        num_branch = randint(1, min(num1, 10))
        parent = choice(nodes)
        parent_ids = parent["input_ids"]
        for _ in range(num_branch):
            unique_len = randint(0, chunk_len)
            decode_len = randint(0, chunk_len)
            token_id = randint(0, 32000)
            if unique_len > 0:
                child_input_ids = parent_ids + [token_id] * unique_len
            else:
                child_input_ids = parent_ids
            child = {
                "input_ids": child_input_ids,
                "decode_len": decode_len,
            }
            extend(child)

        num1 -= num_branch

    random.shuffle(nodes)
    return nodes


def run_radix_attention_test(base_url: str):
    nodes = gen_radix_tree()
    data = {
        "input_ids": [node["input_ids"] for node in nodes],
        "sampling_params": [
            {"max_new_tokens": node["decode_len"], "temperature": 0} for node in nodes
        ],
    }

    res = requests.post(base_url + "/generate", json=data)
    assert res.status_code == 200
