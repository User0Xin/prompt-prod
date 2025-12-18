import torch
from model import PromptCLIP
from client import local_train
from server import fedavg_prompt
from data import get_client_loader
from evaluation import evaluate
from data import get_client_loader, get_test_loader

device = "cuda" if torch.cuda.is_available() else "cpu"

classnames = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

num_clients = 5
num_rounds = 10

# 初始化全局模型
global_model = PromptCLIP(classnames, device).to(device)

test_loader = get_test_loader()


for r in range(num_rounds):
    client_models = []

    for cid in range(num_clients):
        loader = get_client_loader(cid, num_clients)
        local_model = local_train(
            global_model, loader, device, epochs=1
        )
        client_models.append(local_model)

    global_model = fedavg_prompt(global_model, client_models)
    print(f"Round {r+1} finished")
    # ===== 评估 =====
    acc = evaluate(global_model, test_loader, device)
    print(f"Round {r + 1}: Global Test Accuracy = {acc:.4f}")
