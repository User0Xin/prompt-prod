import torch
import torch.nn as nn
import copy


def local_train(model, dataloader, device, epochs=1, lr=1e-3):
    model = copy.deepcopy(model)
    model.train()

    optimizer = torch.optim.Adam(
        model.image_prompt.parameters(), lr=lr
    )
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model
