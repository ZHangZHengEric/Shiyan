"""Check that every training image independently selects the correct mesh."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import ViewEncoder


def margin(logits, labels):
    selected = logits.gather(1, labels[:, None]).squeeze(1)
    competition = logits.scatter(1, labels[:, None], -torch.inf).amax(dim=1)
    return selected - competition


@torch.no_grad()
def predict(model, images):
    return torch.cat([model(batch) for batch in images.split(64)])


def pixels(images):
    return (
        torch.from_numpy(np.stack(images)).cuda().permute(0, 1, 4, 2, 3).float() / 127.5
        - 1
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(472)
    torch.cuda.set_per_process_memory_fraction(0.22)
    checkpoint = torch.load(args.images, map_location="cpu", weights_only=True)
    model = ViewEncoder(len(checkpoint["assets"])).cuda().eval()
    model.load_state_dict(checkpoint["state"])
    training, test = [], []
    for item in checkpoint["assets"]:
        with np.load(args.views / f"{item['digest']}.npz", allow_pickle=False) as data:
            training.append(data["train"])
            test.append(data["test"])
    training = pixels(training)
    classes, views = training.shape[:2]
    training = training.flatten(0, 1)
    labels = torch.arange(classes, device="cuda").repeat_interleave(views)
    initial = margin(predict(model, training), labels)
    after = initial
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002, weight_decay=0)
    epochs = 0
    for epoch in range(1, 31):
        if after.min() > 0.08:
            break
        # Freeze batch-normalization statistics to match the deployed encoder.
        for indices in torch.randperm(len(labels), device="cuda").split(64):
            logits = model(training[indices])
            loss = F.relu(0.25 - margin(logits, labels[indices])).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        epochs = epoch
        after = margin(predict(model, training), labels)
    if after.min() <= 0:
        raise RuntimeError("at least one training image still selects the wrong mesh")
    checkpoint["state"] = {
        key: value.cpu() for key, value in model.state_dict().items()
    }
    test_logits = predict(model, pixels(test).flatten(0, 1)).reshape(
        classes, -1, classes
    )
    labels_by_asset = torch.arange(classes, device="cuda")
    eight = test_logits[:, :8].mean(dim=1).argmax(dim=1)
    report = {
        "training_images": len(after),
        "initial_correct": int((initial > 0).sum().item()),
        "final_correct": int((after > 0).sum().item()),
        "minimum_logit_margin": float(after.min().item()),
        "fine_tune_epochs": epochs,
        "unseen_eight_view_groups": classes,
        "unseen_eight_view_correct": int((eight == labels_by_asset).sum().item()),
    }
    checkpoint["training_view_check"] = report
    torch.save(checkpoint, args.output)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
