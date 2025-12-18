import torch


def fedavg_prompt(global_model, client_models):
    global_prompt = global_model.image_prompt.prompt.data

    global_prompt.zero_()
    for cm in client_models:
        global_prompt += cm.image_prompt.prompt.data
    global_prompt /= len(client_models)

    global_model.image_prompt.prompt.data = global_prompt
    return global_model
