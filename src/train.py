"""
train.py — Training loops for the Colored-MNIST shortcut experiments

Functions
---------
Task 1 (baseline)
  train_baseline()       : standard cross-entropy on SimpleCNN

Task 4B (debiasing)
  curriculum_strength()  : masking schedule over epochs
  make_masked_view()     : curriculum background suppression
  symmetric_kl_logits()  : two-view consistency loss
  feature_loss()         : cosine-distance embedding alignment
  activation_attention_map() : lightweight CAM surrogate
  attention_loss()       : foreground-attention regularisation
  total_loss()           : full Task 4B composite loss
  train_task4b()         : Task 4B training loop (StrongerSpatialCNN)
  train_baseline_strong(): baseline with StrongerSpatialCNN for fair comparison
  train_old_fg()         : simpler foreground-only ablation

All loops return (model, history) where history is a list of per-epoch dicts.
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import SimpleCNN, StrongerSpatialCNN
from evaluate import evaluate_simple, evaluate_with_mask, activation_attention_map


# ===========================================================================
# Task 1 — Baseline training (SimpleCNN, cross-entropy only)
# ===========================================================================

def train_baseline_simple(
    train_loader,
    easy_loader,
    hard_loader,
    device,
    total_epochs: int = 15,
    lr: float = 0.007,
):
    """
    Train SimpleCNN with plain cross-entropy on the biased Easy set.

    This is Task 1: the model is expected to learn the color shortcut
    because color is a stronger signal than shape in this distribution.

    Returns
    -------
    model   : trained SimpleCNN (best hard-set checkpoint)
    history : list of dicts with keys
              epoch, train_acc, easy_acc, hard_acc
    """
    model     = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history   = []
    best_hard = -1
    best_state = None

    for epoch in range(1, total_epochs + 1):
        model.train()
        correct, total = 0, 0

        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            correct += out.argmax(1).eq(lbls).sum().item()
            total   += lbls.size(0)

        train_acc = 100 * correct / total
        easy_acc  = evaluate_simple(model, easy_loader, device)
        hard_acc  = evaluate_simple(model, hard_loader, device)

        row = dict(epoch=epoch, train_acc=train_acc,
                   easy_acc=easy_acc, hard_acc=hard_acc)
        history.append(row)

        if hard_acc > best_hard:
            best_hard  = hard_acc
            best_state = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch:>2} | Train {train_acc:5.1f}% | "
              f"Easy {easy_acc:5.1f}% | Hard {hard_acc:5.1f}%")

    model.load_state_dict(best_state)
    return model, history


# ===========================================================================
# Task 4B helpers
# ===========================================================================

def curriculum_strength(epoch: int, total_epochs: int = 30) -> float:
    """
    Background-suppression strength schedule.

    Ramps from ~0.15 at epoch 1 to ~0.90 at epoch total_epochs in three phases:
      Phase 1 (0–20%): gentle warm-up from 0.15 to 0.25
      Phase 2 (20–65%): main ramp from 0.25 to 0.70
      Phase 3 (65–100%): final push from 0.70 to 0.90
    """
    progress = min(1.0, max(0.0, (epoch - 1) / max(1, total_epochs - 1)))
    if progress < 0.20:
        return 0.15 + 0.10 * (progress / 0.20)
    if progress < 0.65:
        return 0.25 + 0.45 * ((progress - 0.20) / 0.45)
    return 0.70 + 0.20 * ((progress - 0.65) / 0.35)


def make_masked_view(
    images: torch.Tensor,
    masks:  torch.Tensor,
    strength: float,
) -> torch.Tensor:
    """
    Gradually suppress background color by blending toward neutral (black).

    masked_pixel = image_pixel   if pixel is foreground (mask=1)
    masked_pixel = (1-s)*image   if pixel is background (mask=0)

    strength=0 → unchanged; strength=1 → background completely zeroed.
    """
    neutral    = torch.zeros_like(images)
    background = (1.0 - strength) * images + strength * neutral
    return images * masks + background * (1.0 - masks)


def symmetric_kl_logits(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Symmetric KL divergence between two softened softmax distributions."""
    log_pa = F.log_softmax(logits_a / temperature, dim=1)
    log_pb = F.log_softmax(logits_b / temperature, dim=1)
    pa, pb = log_pa.exp(), log_pb.exp()
    return 0.5 * (
        F.kl_div(log_pa, pb, reduction='batchmean') +
        F.kl_div(log_pb, pa, reduction='batchmean')
    ) * temperature ** 2


def feature_loss(
    h_full:   torch.Tensor,
    h_masked: torch.Tensor,
) -> torch.Tensor:
    """1 − cosine_similarity between two embedding vectors (mean over batch)."""
    return (1.0 - F.cosine_similarity(h_full, h_masked, dim=1)).mean()


def attention_loss(
    fmap:  torch.Tensor,
    masks: torch.Tensor,
    eps:   float = 1e-8,
):
    """
    Foreground-attention regularisation.

    Penalises the model when feature-map energy concentrates on background
    pixels rather than digit strokes.

    Returns
    -------
    loss   : scalar — negative log of mean foreground attention mass
    fg_avg : scalar detached — mean foreground mass (diagnostic)
    bg_avg : scalar detached — mean background mass (diagnostic)
    """
    attn = activation_attention_map(fmap, out_size=masks.shape[-2:])
    fg   = (attn * masks).flatten(1).sum(1).clamp_min(eps)
    bg   = (attn * (1.0 - masks)).flatten(1).sum(1)
    return -torch.log(fg).mean(), fg.detach().mean(), bg.detach().mean()


def total_loss(
    model,
    images:       torch.Tensor,
    labels:       torch.Tensor,
    masks:        torch.Tensor,
    epoch:        int,
    total_epochs: int = 30,
    lambda_cons:  float = 0.7,
    lambda_feat:  float = 0.5,
    lambda_attn:  float = 0.6,
    temperature:  float = 2.0,
):
    """
    Task 4B composite loss.

    L = L_cls_full + L_cls_masked
      + warmup * (lambda_cons * L_cons
                + lambda_feat * L_feat
                + lambda_attn * L_attn)

    Auxiliary terms are linearly warmed up over the first 5 epochs so that
    the model first learns a basic classifier before the consistency /
    spatial constraints kick in.

    Returns
    -------
    loss    : total scalar loss
    logits  : logits from the full (unmasked) view — used for accuracy
    metrics : dict of scalar tensors for logging
    """
    strength = curriculum_strength(epoch, total_epochs)
    masked   = make_masked_view(images, masks, strength)

    z_full, h_full, fmap_full = model(images, return_features=True)
    z_mask, h_mask, fmap_mask = model(masked, return_features=True)

    cls_full = F.cross_entropy(z_full, labels)
    cls_mask = F.cross_entropy(z_mask, labels)
    cons     = symmetric_kl_logits(z_full, z_mask, temperature)
    feat     = feature_loss(h_full, h_mask)

    attn_full, fg_full, bg_full = attention_loss(fmap_full, masks)
    attn_mask, fg_mask, bg_mask = attention_loss(fmap_mask, masks)
    attn     = attn_full + 0.5 * attn_mask

    warm  = min(1.0, epoch / 5.0)
    loss  = (cls_full + cls_mask
             + warm * (lambda_cons * cons
                       + lambda_feat * feat
                       + lambda_attn * attn))

    metrics = {
        'cls_full':   cls_full.detach(),
        'cls_masked': cls_mask.detach(),
        'cons':       cons.detach(),
        'feat':       feat.detach(),
        'attn':       attn.detach(),
        'fg_full':    fg_full,
        'bg_full':    bg_full,
        'fg_masked':  fg_mask,
        'bg_masked':  bg_mask,
        'strength':   torch.tensor(strength),
    }
    return loss, z_full, metrics


# ---------------------------------------------------------------------------
# Optimiser factory (shared by all Task 4B loops)
# ---------------------------------------------------------------------------

def _make_opt_sched(model, total_epochs: int):
    opt  = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_epochs, eta_min=2e-5)
    return opt, sched


# ===========================================================================
# Task 4B training loops
# ===========================================================================

def train_baseline_strong(
    train_loader,
    easy_loader,
    hard_loader,
    device,
    total_epochs: int = 15,
):
    """
    Baseline training with StrongerSpatialCNN — cross-entropy only.
    Used as a fair comparison for the Task 4B debiasing run.
    """
    model = StrongerSpatialCNN().to(device)
    opt, sched = _make_opt_sched(model, total_epochs)

    history    = []
    best_hard  = -1
    best_state = None

    print('Training baseline (StrongerSpatialCNN)')
    for ep in range(1, total_epochs + 1):
        model.train()
        correct = total = loss_sum = 0

        for images, labels, masks in train_loader:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(images)
            loss   = F.cross_entropy(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            correct  += logits.argmax(1).eq(labels).sum().item()
            total    += labels.size(0)
            loss_sum += loss.item() * labels.size(0)

        sched.step()
        easy_res = evaluate_with_mask(model, easy_loader, device)
        hard_res = evaluate_with_mask(model, hard_loader, device)

        row = dict(epoch=ep,
                   train_loss=loss_sum / total,
                   train_acc=100 * correct / total,
                   easy_acc=easy_res['full_acc'],
                   hard_acc=hard_res['full_acc'],
                   hard_fg_mass=hard_res['fg_mass'],
                   hard_bg_mass=hard_res['bg_mass'])
        history.append(row)

        if row['hard_acc'] > best_hard:
            best_hard  = row['hard_acc']
            best_state = copy.deepcopy(model.state_dict())

        print(f"Epoch {ep:>2} | Train {row['train_acc']:5.1f}% | "
              f"Easy {row['easy_acc']:5.1f}% | Hard {row['hard_acc']:5.1f}% | "
              f"FG {row['hard_fg_mass']:5.1f}%")

    model.load_state_dict(best_state)
    return model, history


def train_old_fg(
    train_loader,
    easy_loader,
    hard_loader,
    device,
    total_epochs: int = 15,
    lambda_attn:  float = 0.6,
):
    """
    Ablation: foreground-attention regularisation only (no masking, no consistency).
    Used to show that attention loss alone is insufficient.
    """
    model = StrongerSpatialCNN().to(device)
    opt, sched = _make_opt_sched(model, total_epochs)

    history    = []
    best_hard  = -1
    best_state = None

    print('Training old foreground-style comparison')
    for ep in range(1, total_epochs + 1):
        model.train()
        correct = total = 0
        sums = {'loss': 0.0, 'cls_full': 0.0, 'attn': 0.0}

        for images, labels, masks in train_loader:
            images, labels, masks = images.to(device), labels.to(device), masks.to(device)
            opt.zero_grad(set_to_none=True)

            z, h, fmap = model(images, return_features=True)
            cls = F.cross_entropy(z, labels)
            attn_val, fg, bg = attention_loss(fmap, masks)
            loss = cls + lambda_attn * attn_val

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            b        = labels.size(0)
            correct  += z.argmax(1).eq(labels).sum().item()
            total    += b
            sums['loss']     += loss.item() * b
            sums['cls_full'] += cls.detach().item() * b
            sums['attn']     += attn_val.detach().item() * b

        sched.step()
        easy_res = evaluate_with_mask(model, easy_loader, device)
        hard_res = evaluate_with_mask(model, hard_loader, device)

        row = dict(epoch=ep,
                   train_loss=sums['loss'] / total,
                   cls_full=sums['cls_full'] / total,
                   attn=sums['attn'] / total,
                   train_acc=100 * correct / total,
                   easy_acc=easy_res['full_acc'],
                   hard_acc=hard_res['full_acc'],
                   hard_fg_mass=hard_res['fg_mass'],
                   hard_bg_mass=hard_res['bg_mass'])
        history.append(row)

        if row['hard_acc'] > best_hard:
            best_hard  = row['hard_acc']
            best_state = copy.deepcopy(model.state_dict())

        print(f"Epoch {ep:>2} | Train {row['train_acc']:5.1f}% | "
              f"Easy {row['easy_acc']:5.1f}% | Hard {row['hard_acc']:5.1f}% | "
              f"FG {row['hard_fg_mass']:5.1f}%")

    model.load_state_dict(best_state)
    return model, history


def train_task4b(
    train_loader,
    easy_loader,
    hard_loader,
    device,
    total_epochs: int = 30,
    patience:     int = 8,
    lambda_cons:  float = 0.7,
    lambda_feat:  float = 0.5,
    lambda_attn:  float = 0.6,
):
    """
    Full Task 4B training: curriculum masking + two-view consistency
    + feature alignment + foreground-attention regularisation.

    Stops early if hard-set accuracy does not improve for `patience`
    consecutive epochs (only active after epoch 12).

    Returns
    -------
    model   : StrongerSpatialCNN with best hard-set checkpoint loaded
    history : list of dicts (one per epoch)
    """
    model = StrongerSpatialCNN().to(device)
    opt, sched = _make_opt_sched(model, total_epochs)

    history    = []
    best_hard  = -1
    best_state = None
    since      = 0

    loss_keys = ['loss', 'cls_full', 'cls_masked', 'cons', 'feat',
                 'attn', 'fg_full', 'bg_full']

    print('Training Task 4B')
    for ep in range(1, total_epochs + 1):
        model.train()
        correct = total = 0
        sums = {k: 0.0 for k in loss_keys}

        for images, labels, masks in train_loader:
            images, labels, masks = images.to(device), labels.to(device), masks.to(device)
            opt.zero_grad(set_to_none=True)

            loss, logits, met = total_loss(
                model, images, labels, masks, ep,
                total_epochs=total_epochs,
                lambda_cons=lambda_cons,
                lambda_feat=lambda_feat,
                lambda_attn=lambda_attn,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            b        = labels.size(0)
            correct  += logits.argmax(1).eq(labels).sum().item()
            total    += b
            sums['loss'] += loss.item() * b
            for k in ['cls_full', 'cls_masked', 'cons', 'feat', 'attn',
                      'fg_full', 'bg_full']:
                sums[k] += met[k].item() * b

        sched.step()
        easy_res = evaluate_with_mask(model, easy_loader, device, epoch=ep)
        hard_res = evaluate_with_mask(model, hard_loader, device, epoch=ep)

        row = dict(
            epoch=ep,
            train_acc=100 * correct / total,
            train_loss=sums['loss'] / total,
            **{k: sums[k] / total for k in ['cls_full', 'cls_masked', 'cons', 'feat', 'attn']},
            easy_acc=easy_res['full_acc'],
            hard_acc=hard_res['full_acc'],
            easy_masked_acc=easy_res.get('masked_acc', float('nan')),
            hard_masked_acc=hard_res.get('masked_acc', float('nan')),
            hard_fg_mass=hard_res['fg_mass'],
            hard_bg_mass=hard_res['bg_mass'],
            mask_strength=curriculum_strength(ep, total_epochs),
        )
        history.append(row)

        if row['hard_acc'] > best_hard:
            best_hard  = row['hard_acc']
            best_state = copy.deepcopy(model.state_dict())
            since      = 0
        else:
            since += 1

        print(
            f"Epoch {ep:>2} | Train {row['train_acc']:5.1f}% | "
            f"Easy {row['easy_acc']:5.1f}% | Hard {row['hard_acc']:5.1f}% | "
            f"Hard-masked {row['hard_masked_acc']:5.1f}% | "
            f"FG {row['hard_fg_mass']:5.1f}% | str {row['mask_strength']:.2f}"
        )

        if ep >= 12 and since >= patience:
            print(f"Early stopping at epoch {ep}; best hard accuracy was {best_hard:.1f}%")
            break

    model.load_state_dict(best_state)
    return model, history
