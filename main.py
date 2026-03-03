import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time

from module1 import (
    build_resnet_multi_system, evaluate_all_resnet_systems,
    RESNET_SYSTEMS_CONFIG
)
from helper_resnet import train_all_resnet_systems

torch.backends.cudnn.benchmark = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 256
N_CLASSES = 10
LEARNRATE = 0.1
EPOCHS = 200

torch.manual_seed(42)

# ── Data loaders ──────────────────────────────────────────────────────────────
normalize = transforms.Normalize(
    mean=[0.4377, 0.4438, 0.4728],
    std=[0.1980, 0.2010, 0.1970]
)

trainingdata_transform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])

train_set = datasets.SVHN('./data', 'train', transform=trainingdata_transform, download=True)
val_set   = datasets.SVHN('./data', 'test', transform=val_transform, download=True)

train_ds = train_set
train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=4, pin_memory=True,
    persistent_workers=True, prefetch_factor=2
)
val_loader = DataLoader(
    val_set, batch_size=2 * BATCH_SIZE, shuffle=False,
    num_workers=4, pin_memory=True,
    persistent_workers=True, prefetch_factor=2
)

# ── Build single backbone + auxiliary classifiers ─────────────────────────────
backbone, aux_classifiers = build_resnet_multi_system(train_loader)
print(f"Backbone layers: {[l.name for l in backbone.layers]}")
print(f"Aux classifiers: {[('backbone_FC' if a is None else a.shape) for a in aux_classifiers]}")

FOLDER = './saved_models_p1_backbone'
os.makedirs(FOLDER, exist_ok=True)

t0 = time.time()
best_accs = [0.0] * len(RESNET_SYSTEMS_CONFIG)

PATIENCE = 20
best_val = 0.0
no_improve = 0

for epoch in range(EPOCHS):

    backbone.train()

    for batch_idx, (x, y) in enumerate(train_loader):
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        aux_classifiers = train_all_resnet_systems(
            backbone, aux_classifiers, RESNET_SYSTEMS_CONFIG,
            epoch_no=epoch, batch_no=batch_idx,
            x=x, y=y,
            epochs=EPOCHS, gain=LEARNRATE, auto=True
        )

    # ——— end of epoch: evaluate & save —————————————————————
    backbone.eval()
    print(f"\n=== Epoch {epoch}  ({time.time()-t0:.1f}s) ===")

    train_accs = evaluate_all_resnet_systems(
        backbone, aux_classifiers, RESNET_SYSTEMS_CONFIG, train_loader
    )
    val_accs = evaluate_all_resnet_systems(
        backbone, aux_classifiers, RESNET_SYSTEMS_CONFIG, val_loader
    )

    for k in range(len(RESNET_SYSTEMS_CONFIG)):
        acc_tr, acc_val = train_accs[k], val_accs[k]
        if acc_val > best_accs[k]:
            best_accs[k] = acc_val
            print(f"  → system{k} NEW BEST val={acc_val:.2f}% @ epoch {epoch}")
        else:
            print(f"    system{k} train={acc_tr:.2f}% val={acc_val:.2f}%")

    headline_val = val_accs[-1]

    # save best checkpoint
    if headline_val > best_val + 1e-6:
        best_val = headline_val
        no_improve = 0
        torch.save({
            'backbone': backbone.state_dict(),
            'aux_classifiers': aux_classifiers,
            'epoch': epoch,
            'best_accs': best_accs,
        }, f"{FOLDER}/best_model.pt")
    else:
        no_improve += 1

    print(f"[patience] val={headline_val:.2f}% best={best_val:.2f}% "
          f"(no_improve={no_improve}/{PATIENCE})")

    if no_improve >= PATIENCE:
        print(f"Early stopping at epoch {epoch} (best val {best_val:.2f}%)")
        break

    if (epoch + 1) % 10 == 0:
        torch.save({
            'backbone': backbone.state_dict(),
            'aux_classifiers': aux_classifiers,
            'epoch': epoch,
        }, f"{FOLDER}/ckpt_e{epoch}.pt")

print("Done. total time:", time.time() - t0)
