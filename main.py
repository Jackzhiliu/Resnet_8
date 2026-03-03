import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import time

from module1 import r0, r1, r2, r3, r4, r5, r6
from helper_resnet import inc_train_resnet_e2e

torch.backends.cudnn.benchmark = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 256
N_CLASSES = 10
LEARNRATE = 0.1
EPOCHS = 200

torch.manual_seed(42)

def get_set_conv_weights(src, dst):
    """Copy *all* conv-layer weights from src→dst in-place."""
    conv_idxs = [i for i,lay in enumerate(src.layers) if lay.name=='conv']
    for i in conv_idxs:
        dst_l = dst.layers[i].weights
        src_l = src.layers[i].weights
        dst_l.weight.data.copy_(src_l.weight.data)
        if (src_l.bias is not None) and (dst_l.bias is not None):
            dst_l.bias.data.copy_(src_l.bias.data)

def save_best(modelnum, epoch, acc, best_acc, model, folder):
    if acc[1] > best_acc:
        torch.save(model, f"{folder}/model{modelnum}_best.pkl")
        best_acc = acc[1]
        model.save_best_accu(modelnum, epoch, acc)
        print(f"→ model{modelnum} new best {best_acc:.2f}% @ epoch {epoch}")
    torch.save(model, f"{folder}/model{modelnum}_last.pkl")
    return best_acc

# ── Data loaders (same as before) ─────────────────────────────────────────────
normalize = transforms.Normalize(
    mean=[0.4377, 0.4438, 0.4728],
    std=[0.1980, 0.2010, 0.1970]
)

trainingdata_transform = transforms.Compose([
    # transforms.RandomHorizontalFlip(),
    # transforms.RandomCrop(32,4),
    transforms.ToTensor(),
    normalize,
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])

# Loading SVHN dataset
train_set = datasets.SVHN('./data', 'train', transform=trainingdata_transform, download=True)
val_set   = datasets.SVHN('./data', 'test', transform=val_transform, download=True)

# # Loading CIFAR 10 dataset
# train_set = datasets.CIFAR10(root='./data', train=True, transform=trainingdata_transform, download=True)
# val_set = datasets.CIFAR10(root='./data', train=False, transform=val_transform, download=True)

# # train_size = int(0.7 * len(train_set))
# train_size = int(0.9 * len(train_set))
# train_ds, _ = random_split(train_set, [train_size, len(train_set)-train_size])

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


# === Instantiate progressive ResNet models ===
# Build all progressive models using the SAME loader
constructors = [r0,r1,r2,r3,r4,r5,r6]
models = [ctor(train_loader).to(DEVICE) for ctor in constructors]

# === DEBUG SWITCHES ===
TINY_OVERFIT = False
TINY_N = 128
CURRICULUM_MAX_K = 6          # will run r0..r6
STEPS_PER_DEPTH = 150         # tiny updates at each depth

if TINY_OVERFIT:
    from torch.utils.data import Subset

    print(f"debugging on subset curriculum r0..r{CURRICULUM_MAX_K}")
    # 1) tiny subset (fixed, no shuffle)
    tiny_idx = list(range(min(TINY_N, len(train_set))))
    tiny_ds = Subset(train_set, tiny_idx)
    tiny_loader = DataLoader(tiny_ds, batch_size=TINY_N, shuffle=False)

    # 2) Build all models up-front (r0..rK) so we can copy convs forward
    constructors = [r0, r1, r2, r3, r4, r5, r6]
    K = CURRICULUM_MAX_K
    models = [constructors[k](tiny_loader).to(DEVICE, non_blocking=True) for k in range(K + 1)]

    # 3) Grab the single tiny batch we’ll memorize
    x_tiny, y_tiny = next(iter(tiny_loader))
    x_tiny = x_tiny.to(DEVICE, non_blocking=True)
    y_tiny = y_tiny.to(DEVICE, non_blocking=True)
    print("labels unique:", torch.unique(y_tiny).tolist())

    # 4) Curriculum: train r0, copy convs → r1, train r1, ... until rK
    for k in range(K + 1):
        print(f"\n==== Tiny curriculum: training r{k} for {STEPS_PER_DEPTH} steps ====")
        # skip flag rule matches your main loop: r2, r4, … get skip=True
        use_skip = (k % 2 == 0) and (k != 0)
        # not the final full resnet → no GAP here
        pool_layer = 'avg' if k == K else None

        for step in range(STEPS_PER_DEPTH):
            inc_train_resnet_e2e(
                models[k], batch_idx=0, epoch=0,
                x=x_tiny, y=y_tiny,
                ker=0, stri=0,
                pool_layer=pool_layer,
                epochs=1, gain=LEARNRATE,
                use_skip=use_skip, auto=True
            )
            if (step % 50) == 0:
                acc = models[k].evaluate_both(0, tiny_loader, tiny_loader)
                print(f"[r{k} tiny step {step}] acc={acc}")

        # evaluate once more at the end of depth k
        acc = models[k].evaluate_both(0, tiny_loader, tiny_loader)
        print(f"[r{k} tiny final] acc={acc}")

        # 5) propagate convs forward to bootstrap the next depth
        if k < K:
            get_set_conv_weights(models[k], models[k+1])
            print(f"→ copied convs r{k} → r{k+1}")

    # 6) stop here (don’t run full training)
    raise SystemExit
    
x, y = next(iter(train_loader))
models[2].eval()
with torch.no_grad():
    out = models[2](x.to(DEVICE, non_blocking=True))
print("r2 forward OK, output shape:", out.shape)

FOLDER = './saved_models_reuse_fixed_a_fulltrainset'
os.makedirs(FOLDER, exist_ok=True)

t0 = time.time()
best_accs = [0. for _ in range(len(models))]

# Early-stop-by-patience on deepest model’s val acc
PATIENCE = 20
best_val = 0.0
no_improve = 0
for epoch in range(EPOCHS):

    for m in models:      # optional now; future-proof
        m.train()
    # last_fetch = time.time()
    for batch_idx, (x, y) in enumerate(train_loader):
        # print(f"[b{batch_idx}] data_wait={time.time()-last_fetch:.3f}s")

        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        for k, model in enumerate(models):
            # only r2, r4, …, r18 get skip=True
            pool = 'avg' if k == len(models)-1 else None
            use_skip = (k % 2 == 0) and (k != 0)
            # t1 = time.time()
            inc_train_resnet_e2e(
                model, batch_idx, epoch,
                x, y,
                ker=0, stri=0,
                pool_layer=pool,
                epochs=EPOCHS, gain=LEARNRATE,
                use_skip=use_skip, auto=True
            )
            # print(f"[b{batch_idx}] model{k}.step={time.time()-t1:.3f}s")
            if k < len(models)-1:
                # t2 = time.time()
                get_set_conv_weights(models[k], models[k+1])
                # print(f"[b{batch_idx}] conv_copy={time.time()-t2:.3f}s")
            
        # last_fetch = time.time()

    # ——— end of epoch: evaluate & save —————————————————————
    for m in models:
        m.eval()
    print(f"\n=== Epoch {epoch}  ({time.time()-t0:.1f}s) ===")

    headline_val = None
    for k,model in enumerate(models):
        # evaluate on train/val
        # t_eval_k = time.time()
        tr_acc = model.evaluate_both(k, train_loader, val_loader)
        # print(f"[epoch {epoch}] eval.model{k}={time.time()-t_eval_k:.3f}s")
        best_accs[k] = save_best(k, epoch, tr_acc, best_accs[k], model, FOLDER)
        if k == len(models) - 1:
            headline_val = tr_acc[1]

    # Early-stop check
    if headline_val is not None:
        if headline_val > best_val + 1e-6:
            best_val = headline_val
            no_improve = 0
        else:
            no_improve += 1
        print(f"[patience] val={headline_val:.2f}% best={best_val:.2f}% "
            f"(no_improve={no_improve}/{PATIENCE})")
        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (best val {best_val:.2f}%)")
            break
print("Done. total time:", time.time()-t0)