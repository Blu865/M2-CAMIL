import importlib.util
import os
import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from dataset.dataset_generic import collate_single, save_splits


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_model(args):
    model_path = os.path.join(
        os.path.dirname(__file__), "..", "model", "M2-CAMIL.py"
    )
    spec = importlib.util.spec_from_file_location("m2_camil", model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load model from {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.M2CAMIL(
        in_dim=args.in_dim,
        slide_in_dim=args.slide_in_dim,
        n_classes=args.n_classes,
        dropout=args.dropout,
        act=args.activation,
        clinical_out_dim=args.clinical_out_dim,
    )


def make_loader(dataset, training, args):
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=training,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_single,
    )


def unpack_batch(batch, device):
    (he_patch, he_slide, ki67_patch, ki67_slide, clinical), label = batch
    tensors = (
        he_patch.to(device),
        he_slide.to(device),
        ki67_patch.to(device),
        ki67_slide.to(device),
        clinical.to(device),
    )
    return tensors, label.to(device)


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    total_loss = 0.0
    labels = []
    probabilities = []
    predictions = []

    for batch in loader:
        inputs, label = unpack_batch(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits, probs, preds, _, _ = model(*inputs)
            loss = criterion(logits, label)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        labels.append(label.item())
        probabilities.append(probs.detach().cpu().numpy()[0])
        predictions.append(preds.item())

    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    predictions = np.asarray(predictions)
    accuracy = accuracy_score(labels, predictions)
    try:
        if probabilities.shape[1] == 2:
            auc = roc_auc_score(labels, probabilities[:, 1])
        else:
            auc = roc_auc_score(
                labels,
                probabilities,
                multi_class="ovr",
                labels=np.arange(probabilities.shape[1]),
            )
    except ValueError:
        auc = float("nan")

    return {
        "loss": total_loss / max(len(loader), 1),
        "accuracy": accuracy,
        "auc": auc,
        "labels": labels,
        "probabilities": probabilities,
        "predictions": predictions,
    }


def train(datasets, fold, args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset, val_dataset = datasets
    train_loader = make_loader(train_dataset, True, args)
    val_loader = make_loader(val_dataset, False, args)

    model = load_model(args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = torch.nn.CrossEntropyLoss()
    best_auc = float("-inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer, device, training=True
        )
        val_metrics = run_epoch(
            model, val_loader, criterion, optimizer, device, training=False
        )
        val_auc = val_metrics["auc"]
        score = -float("inf") if np.isnan(val_auc) else val_auc
        if score > best_auc:
            best_auc = score
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        print(
            f"Fold {fold} | Epoch {epoch:03d} | "
            f"train_loss {train_metrics['loss']:.4f} | "
            f"val_loss {val_metrics['loss']:.4f} | "
            f"val_auc {val_metrics['auc']:.4f} | "
            f"val_acc {val_metrics['accuracy']:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(args.results_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.results_dir, f"fold_{fold}_checkpoint.pt")
    torch.save(model.state_dict(), checkpoint_path)
    save_splits(datasets, os.path.join(args.results_dir, f"fold_{fold}_splits.csv"))

    final_metrics = run_epoch(
        model, val_loader, criterion, optimizer, device, training=False
    )
    results = {
        "fold": fold,
        "val_auc": final_metrics["auc"],
        "val_accuracy": final_metrics["accuracy"],
        "checkpoint": checkpoint_path,
    }
    return results, final_metrics["auc"], final_metrics["accuracy"]

