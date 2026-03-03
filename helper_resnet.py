import numpy as np
import time
import torch
import torch.nn.functional as f
import math
import my_functionaladj as mf
import os
import torch.nn as nn
import time 

np.set_printoptions(threshold=np.inf)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)
# FOLDER = 'saved_models'
# FOLDER_e2e = 'saved_models_e2e'

def one_hot_embedding(labels, num_classes):
    """Embedding labels to one-hot form.

    Args:
      labels: (LongTensor) class labels, sized [N,].
      num_classes: (int) number of classes.

    Returns:
      (tensor) encoded labels, sized [N, #classes].
    """
    y = torch.eye(num_classes, device=labels.device)
    return y[labels]


def gain_schedule_old(loop, j):
    gain = 1
    if loop > 1:
        if j >= math.ceil(loop / 2):
            gain = 1 / 2
        if j >= math.ceil(3 * loop / 4) and loop > 4:
            gain = 1 / 4
        if j >= loop - 2 and loop > 5:
            gain = 1 / 20
        if j == loop - 1 and loop > 8:
            gain = 1 / 200
    return gain


# def gain_schedule(loop, j):
#     gain = 1
#     return gain

def gain_schedule(total_epochs, epoch, min_ratio=0.05):
    import math
    t = epoch / max(1, total_epochs - 1)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))

def create_matrix_x(x, _filter, stride, pad):
    shape_filter = _filter.shape
    matrix_x = f.unfold(x, (shape_filter[2], shape_filter[3]), stride=stride, padding=pad)
    return matrix_x

#### per sample tuner ###
def _lyap_proxy(e, fc_in, e_conv, patch, gain, alpha_w, alpha_v):
    """
    Scalar proxy of your Eq.(28) for one (conv + fc) pair:

      negative terms  :  -2 ||e||^2 * gain  (fc block)
                         -2 ||e||^2 * gain  (conv block)
      positive terms  :  + alpha_w * (gain^2) * ||e||^2 * ||fc_in||^2
                         + alpha_v * || gain * (e_conv @ patch.T) ||_F^2

    e        : [M,1]      output error after head (your y_true - y_pred)
    fc_in    : [d,1]      column vector fed to the FC
    e_conv   : [F,L]      error at conv pre-activation (after φ′)
    patch    : [Cin*k*k,L]im2col matrix for the conv input
    gain     : scalar L
    alpha_w  : step for FC
    alpha_v  : step for conv
    """
    err2 = (e.t() @ e).squeeze()                      # ||e||^2
    fc2  = (fc_in.t() @ fc_in).squeeze()              # ||fc_in||^2
    D    = e_conv @ patch.t()                         # conv-side quadratic
    D2   = torch.sum((gain * D) ** 2)

    neg = -2.0 * err2 * gain - 2.0 * err2 * gain
    pos = alpha_w * (gain ** 2) * err2 * fc2 + alpha_v * D2
    return (neg + pos).squeeze()                      # scalar tensor

def _tune_gain_alpha(e, fc_in, e_conv, patch,
                     gain_init, alpha_w_init=1.0, alpha_v_init=1.0,
                     max_iter=60, shrink=2.0,
                     alpha_min=1e-3, gain_min=1e-3, ok0_cnt=0):
    """
    Co-tune (alpha_w, alpha_v) and, if needed, 'gain' to make _lyap_proxy < 0.

    Strategy:
      1) try shrinking alphas;
      2) if both alphas hit floor and proxy still >0, shrink gain and reset alphas.

    Returns: tuned_gain (float), a_w (tensor), a_v (tensor), proxy_value (float), n_iters
    """
    dev   = e.device
    dtype = e.dtype

    gain = torch.as_tensor(gain_init, device=dev, dtype=dtype)
    a_w  = torch.as_tensor(alpha_w_init, device=dev, dtype=dtype)
    a_v  = torch.as_tensor(alpha_v_init, device=dev, dtype=dtype)

    s = _lyap_proxy(e, fc_in, e_conv, patch, gain, a_w, a_v)
    it = 0
    while (s > 0).item() and it < max_iter:
        if (a_w > alpha_min) or (a_v > alpha_min):
            a_w = a_w / shrink
            a_v = a_v / shrink
        else:
            if gain > gain_min:
                gain = gain / shrink
                a_w  = torch.tensor(1.0, device=dev, dtype=dtype)
                a_v  = torch.tensor(1.0, device=dev, dtype=dtype)
            else:
                break
        s = _lyap_proxy(e, fc_in, e_conv, patch, gain, a_w, a_v)
        it += 1

    if (s > 0).item():
        a_w = torch.zeros((), device=dev, dtype=dtype)
        a_v = torch.zeros((), device=dev, dtype=dtype)
        ok  = 0
        ok0_cnt += 1
    else:
        ok  = 1

    return gain.item(), a_w, a_v, s.item(), ok, ok0_cnt

#### tuner to reuse previous gain and alpha value if conditions are already met ###
def _tune_gain_alpha_incremental(e, fc_in, e_conv, patch,
                                 prev_gain, prev_aw, prev_av,
                                 gain_init, alpha_w_init=1.0, alpha_v_init=1.0,
                                 max_iter=60, shrink=2.0,
                                 alpha_min=1e-3, gain_min=1e-4,
                                 reuse_cnt=0, tuned_cnt=0, ok0_cnt=0):
    """
    Try previous (gain, a_w, a_v) first; only if proxy > 0, fall back to the normal tuner.
    Returns tuned_gain, a_w, a_v, s_value, ok.
    """
    # quick check with previous values
    s_prev = _lyap_proxy(e, fc_in, e_conv, patch,
                         torch.as_tensor(prev_gain, device=e.device, dtype=e.dtype),
                         torch.as_tensor(prev_aw,   device=e.device, dtype=e.dtype),
                         torch.as_tensor(prev_av,   device=e.device, dtype=e.dtype))

    if (s_prev <= 0).item():
        reuse_cnt += 1
        return float(prev_gain), torch.as_tensor(prev_aw, device=e.device, dtype=e.dtype), \
               torch.as_tensor(prev_av, device=e.device, dtype=e.dtype), float(s_prev.item()), 1, reuse_cnt, tuned_cnt, ok0_cnt

    # otherwise, tune (start from your normal inits; you can also start from prev_* if you prefer)
    tuned_cnt += 1
    tuned_gain, a_w, a_v, s_val, ok, ok0_cnt = _tune_gain_alpha(
        e=e, fc_in=fc_in, e_conv=e_conv, patch=patch,
        gain_init=gain_init, alpha_w_init=alpha_w_init, alpha_v_init=alpha_v_init,
        max_iter=max_iter, shrink=shrink, alpha_min=alpha_min, gain_min=gain_min, ok0_cnt = ok0_cnt
    )
    return tuned_gain, a_w, a_v, s_val, ok, reuse_cnt, tuned_cnt, ok0_cnt

##### closed form tuner #####
def _tune_gain_alpha_closed_form(
    e, fc_in, e_conv, patch,
    gain_init, alpha_w_init=1.0, alpha_v_init=1.0,
    alpha_min=1e-3, gain_min=1e-6
):
    dev, dtype = e.device, e.dtype
    a_w = torch.as_tensor(alpha_w_init, device=dev, dtype=dtype)
    a_v = torch.as_tensor(alpha_v_init, device=dev, dtype=dtype)

    # ----- scalars for s(L) = Q L^2 - 4 e2 L -----
    e2  = (e * e).sum()                      # ||e||^2  (scalar)
    fc2 = (fc_in * fc_in).sum()              # ||fc_in||^2
    D   = e_conv @ patch.t()                 # matrix term
    D2  = (D * D).sum()                      # || e_conv P^T ||_F^2 (scalar)
    Q   = a_w * e2 * fc2 + a_v * D2          # positive scalar

    # Degenerate cases → no step
    if (e2 <= 0) or (Q <= 0):
        tuned_gain = torch.as_tensor(0.0, device=dev, dtype=dtype)
        return float(torch.clamp(tuned_gain, min=gain_min)), a_w, a_v, 0.0, 0

    # ----- choose your safety knobs -----
    beta  = 1.0   # margin in s-space; try 0.10–0.20 (default 0.1)
    gamma = 1.0   # extra safety on the step; set to 1.0 if you want no extra shrink

    # Scale-aware target: s = -tau, guarantees real root
    eps = torch.finfo(dtype).eps
    tau = beta * (4.0 * e2 * e2) / (Q + eps)

    # Solve Q L^2 - 4 e2 L + tau = 0  → larger positive root
    disc   = (4.0 * e2) ** 2 - 4.0 * Q * tau
    disc   = torch.clamp(disc, min=0)
    L_star = (4.0 * e2 + torch.sqrt(disc)) / (2.0 * Q)

    # Optional safety shrink
    tuned_gain = torch.clamp(
        gamma * L_star,
        min=gain_min,
        max=torch.as_tensor(gain_init, device=dev, dtype=dtype)
    )

    # Report s achieved (same algebra as your _lyap_proxy)
    s_val = (-2.0 * e2 * tuned_gain - 2.0 * e2 * tuned_gain
             + a_w * (tuned_gain ** 2) * e2 * fc2
             + a_v * (tuned_gain ** 2) * D2).item()

    return float(tuned_gain), a_w, a_v, s_val, 1

# ── low‐level two‐layer solver with an optional skip injection ─────────────────

#### Split update with snapshot (paper Eq.10) ####
# Conv/FC are updated in separate paths using frozen snapshots:
#   Filter path:     forward/backward with frozen fc_w_bar  → update fil_w  (Eq.15)
#   Classifier path: forward       with frozen fil_w_bar → update fc_w   (Eq.19)
def inc_solve_2_layer_conv_fc_acce(
    epoch_no, batch_no, in_image, out_image,
    ker, stri, slope,
    pool_layer, fil, fc_wei,
    fun_front, fun_after,
    loop, stride, pad, gain, auto, use_skip,
    skip_src=None, skip_stride=1
):

    cur_gain = gain
    cur_alpha_w   = 1.0
    cur_alpha_v   = 1.0
    cur_reuse_cnt = 0
    cur_tuned_cnt = 0
    cur_ok0_cnt   = 0

    B = out_image.shape[0]
    out_image = out_image.view(B, out_image.shape[1], 1).to(DEVICE)

    fil_w = fil.view(fil.shape[0], -1).to(DEVICE)
    fc_w  = fc_wei.to(DEVICE)

    F_out, C_in, kH, kW = fil.shape
    M, in_feat = fc_wei.shape

    # ── batch precompute: im2col patches [B, C_in*kH*kW, L] ──
    all_patches = f.unfold(
        in_image.to(DEVICE), (kH, kW), stride=stride, padding=pad
    )
    L_spatial = all_patches.shape[2]

    # ── batch precompute: skip projection [B, F, L] ──
    all_skip_vecs = None
    if use_skip:
        assert skip_src is not None, "skip_src must be provided when use_skip=True"
        _skip = skip_src.to(DEVICE)
        s = int(skip_stride)
        if s > 1:
            _skip = _skip[:, :, ::s, ::s]
        C_in_prev = _skip.shape[1]
        if C_in_prev != F_out:
            diff = F_out - C_in_prev
            pad_front = diff // 2
            pad_back  = diff - pad_front
            parts = []
            if pad_front > 0:
                parts.append(_skip.new_zeros(_skip.shape[0], pad_front,
                                             _skip.shape[2], _skip.shape[3]))
            parts.append(_skip)
            if pad_back > 0:
                parts.append(_skip.new_zeros(_skip.shape[0], pad_back,
                                             _skip.shape[2], _skip.shape[3]))
            _skip = torch.cat(parts, dim=1)
        all_skip_vecs = _skip.reshape(_skip.shape[0], F_out, -1)

    for _ in range(loop):

        # ===== SNAPSHOT: freeze weights at batch start (paper Eq.10) =====
        fc_w_bar  = fc_w.clone()
        fil_w_bar = fil_w.clone()
        fc_w_bar_t = fc_w_bar.t().contiguous()          # OPT-B

        # ── OPT-3: batch precompute classifier path features (fil_w_bar frozen) ──
        all_conv_act_bar = torch.matmul(fil_w_bar, all_patches)  # [B, F, L]
        if use_skip and all_skip_vecs is not None:
            all_conv_act_bar = all_conv_act_bar + all_skip_vecs

        if fun_front is f.leaky_relu:
            all_conv_out_bar = f.leaky_relu(all_conv_act_bar, negative_slope=slope)
        else:
            all_conv_out_bar = fun_front(all_conv_act_bar)

        if in_feat == F_out:
            H_out = W_out = int(math.sqrt(L_spatial))
            conv_4d_bar = all_conv_out_bar.view(B, F_out, H_out, W_out)
            pool_bar = f.adaptive_avg_pool2d(conv_4d_bar, (1, 1))
            all_fc_in_bar = pool_bar.view(B, F_out, 1)          # [B, F, 1]
        else:
            all_fc_in_bar = all_conv_out_bar.reshape(B, -1, 1)  # [B, F*L, 1]

        for i in range(B):
            patch  = all_patches[i]
            y_true = out_image[i]                               # [M, 1]

            # ═══════ FILTER PATH: forward with FROZEN classifier fc_w_bar (Eq.11,14) ═══════
            conv_act = fil_w @ patch                            # [F, L]
            if use_skip:
                conv_act = conv_act + all_skip_vecs[i]

            if fun_front is f.leaky_relu:
                conv_out = f.leaky_relu(conv_act, negative_slope=slope)
            else:
                conv_out = fun_front(conv_act)

            conv_out_shape = conv_out.shape                     # (F, L)

            if in_feat == F_out:
                H_out = W_out = int(math.sqrt(conv_out_shape[1]))
                conv_4d = conv_out.view(1, F_out, H_out, W_out)
                pool_out = f.adaptive_avg_pool2d(conv_4d, (1, 1))
                fc_in = pool_out.view(F_out, 1)
            else:
                fc_in = conv_out.view(-1, 1)

            y_pred = fun_after(fc_w_bar @ fc_in)                # frozen W_bar
            e = y_true - y_pred

            e_fc = fc_w_bar_t @ e                               # OPT-B: frozen W_bar^T
            if in_feat == F_out:
                L = patch.shape[1]
                e_per_pos = e_fc / L
                e_conv_out = e_per_pos.repeat(1, L).view(-1, 1)
            else:
                e_conv_out = e_fc.view(-1, 1)

            if fun_front is f.leaky_relu:
                dv = torch.where(conv_act > 0,
                                 torch.ones_like(conv_act),
                                 torch.full_like(conv_act, float(slope)))
                dot_value = dv.reshape(-1, 1)
            else:
                dot_value = mf.derivative_fun(fun_front)(conv_act.flatten(), slope).view(-1, 1)

            e_conv_flat = dot_value * e_conv_out
            e_conv      = e_conv_flat.view(conv_out_shape)

            # Precompute filter gradient (shared between proxy check and update)
            D_fil = e_conv @ patch.t()

            # Lyapunov gain/alpha tuning
            if auto and i == 1:
                # Full iterative tuning at 2nd sample
                tuned_gain, alpha_w, alpha_v, _proxy, ok, reuse_cnt, tuned_cnt, ok0_cnt = _tune_gain_alpha_incremental(
                    e=e, fc_in=fc_in, e_conv=e_conv, patch=patch,
                    prev_gain=cur_gain, prev_aw=cur_alpha_w, prev_av=cur_alpha_v,
                    gain_init=gain, alpha_w_init=1.0, alpha_v_init=1.0,
                    max_iter=60, shrink=2.0, alpha_min=1e-3, gain_min=1e-4,
                    reuse_cnt=cur_reuse_cnt, tuned_cnt=cur_tuned_cnt, ok0_cnt=cur_ok0_cnt
                )
                cur_gain, cur_alpha_w, cur_alpha_v = tuned_gain, float(alpha_w), float(alpha_v)
                cur_reuse_cnt, cur_tuned_cnt, cur_ok0_cnt = reuse_cnt, tuned_cnt, ok0_cnt
            elif auto:
                # Per-sample Lyapunov proxy check with closed-form shrink
                # Reuses D_fil (no extra matmul), only scalar ops
                tuned_gain = cur_gain
                alpha_w = torch.as_tensor(cur_alpha_w, device=DEVICE)
                alpha_v = torch.as_tensor(cur_alpha_v, device=DEVICE)

                err2 = (e * e).sum()
                fc2  = (fc_in * fc_in).sum()
                D2   = (D_fil * D_fil).sum()
                g2   = tuned_gain ** 2

                neg = -4.0 * err2 * tuned_gain
                pos = g2 * (alpha_w * err2 * fc2 + alpha_v * D2)

                if (neg + pos > 0).item():
                    scale = (0.9 * (-neg) / (pos + 1e-12)).clamp(max=1.0)
                    alpha_w = alpha_w * scale
                    alpha_v = alpha_v * scale
                    cur_alpha_w = float(alpha_w)
                    cur_alpha_v = float(alpha_v)
            else:
                tuned_gain = cur_gain
                alpha_w = torch.as_tensor(cur_alpha_w, device=DEVICE)
                alpha_v = torch.as_tensor(cur_alpha_v, device=DEVICE)

            # ===== FILTER UPDATE (Eq.15): reuse precomputed D_fil =====
            fil_w = fil_w + alpha_v * tuned_gain * D_fil

            # ═══════ CLASSIFIER PATH: precomputed features from frozen fil_w_bar (Eq.16,19) ═══════
            fc_in_bar = all_fc_in_bar[i]                        # [feat_dim, 1]
            y_c  = fun_after(fc_w @ fc_in_bar)
            e_c  = y_true - y_c

            # ===== CLASSIFIER UPDATE (Eq.19): current W_hat, frozen V_bar features =====
            fc_w = fc_w + alpha_w * tuned_gain * (e_c @ fc_in_bar.t())

    return fil_w.view_as(fil), fc_w, torch.as_tensor(cur_alpha_v, device=DEVICE), (cur_alpha_v * cur_gain), e, slope

# #### closed form ####
# def inc_solve_2_layer_conv_fc_acce(
#     epoch_no, batch_no, in_image, out_image,
#     ker, stri, slope,
#     pool_layer, fil, fc_wei,
#     fun_front, fun_after,
#     loop, stride, pad, gain, auto, use_skip,
#     skip_src=None, skip_stride=1
# ):

#     # reshape targets to [B, M, 1]
#     out_image = out_image.view(out_image.shape[0], out_image.shape[1], 1).to(DEVICE)
#     # flatten filters: fil_w [F, C_in*kH*kW]
#     fil_w = fil.view(fil.shape[0], -1).to(DEVICE)
#     fc_w  = fc_wei.to(DEVICE)

#     alpha_v = torch.tensor(1.0, device=DEVICE)
#     alpha_w = torch.tensor(1.0, device=DEVICE)

#     F, C_in, kH, kW = fil.shape
#     M, in_feat = fc_wei.shape

#     for _ in range(loop):

#         alpha_v.fill_(1.0)
#         alpha_w.fill_(1.0)

#         for i in range(out_image.shape[0]):
#             # 1) build im2col patch matrix [C_in*kH*kW, L]
#             # t0 = time.time()
#             patch = create_matrix_x(in_image[i:i+1].to(DEVICE), fil, stride, pad)[0]
#             # t1 = time.time()
#             y_true = out_image[i]  # [M,1]

#             # 2) conv pre-activation via matrix-multiply
#             conv_act = fil_w @ patch  # [F, L]

#             # t2 = time.time()

#             if use_skip:
#                 # ----- build the true ResNet identity skip -----
#                 assert skip_src is not None, "skip_src must be provided when use_skip=True"
#                 # a) grab X: the input of previous conv (conv 1) [C_in, H, W]
#                 X = skip_src[i:i+1].to(DEVICE)[0]          # [C_in, H, W]  (input to conv1)
                
#                 s = int(skip_stride) if isinstance(skip_stride, (int,)) else int(skip_stride)
#                 # b) spatial downsample if previous conv stride>1 → [C_in, H_out, W_out]
#                 if s > 1:
#                     X = X[:, ::s, ::s]

#                 C_in_prev = X.shape[0]
#                 # c) zero-pad channels to F if C_in != F → [F, H_out, W_out]
#                 if C_in_prev != F:
#                     diff      = F - C_in_prev
#                     pad_front = diff // 2
#                     pad_back  = diff - pad_front
#                     if pad_front > 0:
#                         X = torch.cat([X.new_zeros(pad_front, X.shape[1], X.shape[2]), X], dim=0)
#                     if pad_back > 0:
#                         X = torch.cat([X, X.new_zeros(pad_back, X.shape[1], X.shape[2])], dim=0)

#                 # d) flatten to [F, L] so it matches conv_act
#                 L = patch.shape[1]
#                 skip_vec = X.view(F, L)

#                 # print("------------skip_src:", skip_src[i].shape, "conv_act:", conv_act.shape, "skip_vec:", skip_vec.shape)

#                 # e) add element-wise
#                 conv_act = conv_act + skip_vec
#                 # ------------------------------------------------
#             # t3 = time.time()

#             # 3) apply activation
            # if fun_front is f.leaky_relu:
            #     conv_out = f.leaky_relu(conv_act, negative_slope=slope)  # slope passed in
            # else:
            #     conv_out = fun_front(conv_act)
#             conv_out_shape = conv_out.shape  # (F, L)

#             if in_feat == F:
#                 # we expect conv_out is [F, H_out*W_out], so reshape to [1,F,H_out,W_out]
#                 H_out = W_out = int(math.sqrt(conv_out_shape[1]))
                
#                 conv_4d = conv_out.view(1, F, H_out, W_out)
#                 pool_out = f.adaptive_avg_pool2d(conv_4d, (1,1))
#                 fc_in    = pool_out.view(F,1)  # [64,1]
#             else:
#                 # flatten for FC without adaptive average pooling
#                 fc_in = conv_out.view(-1,1) #[F*L,1]

#             # t4 = time.time()

#             # 4) FC forward + compute error
#             y_lin = fc_w @ fc_in

#             y_pred = fun_after(y_lin) # y shape = [10,1]
            
#             # if i == 0 and (batch_no % 50) == 0:
#                 # yp = y_pred.view(-1)
#                 # print(f"[yp] min={float(yp.min()):.3f} max={float(yp.max()):.3f} mean={float(yp.mean()):.3f}")

#             e = y_true - y_pred
            
#             # t5 = time.time()

#             # 5) backprop into FC‐inputs
#             e_fc = fc_w.t() @ e
#             if in_feat == F:
#                 # L = H_out * W_out  (we used sqrt to find H_out in forward)
#                 L = patch.shape[1]
#                 # e_fc is [F,1] = sum of gradients over L locations
#                 # so each location gets e_fc / L
#                 e_per_pos = e_fc / L              # [F,1]
#                 # now expand to [F, L] and flatten back to [F*L, 1]
#                 e_conv_out = e_per_pos.repeat(1, L).view(-1,1)
#             else:
#                 e_conv_out = e_fc.view(-1,1)

#             # t5a = time.time()

#             if fun_front is f.leaky_relu:
#                 dv = torch.where(conv_act > 0,
#                                 torch.ones_like(conv_act),
#                                 torch.full_like(conv_act, float(slope)))
#                 dot_value = dv.reshape(-1, 1) 
#             else:
#                 dot_value = mf.derivative_fun(fun_front)(conv_act.flatten(), slope).view(-1, 1)

#             e_conv_flat  = dot_value * e_conv_out
#             e_conv       = e_conv_flat.view(conv_out_shape)

#             # t6 = time.time()
#             # 7) adjustment of alpha and gain term
#             if auto:
#                 # t6a = time.time()
#                 tuned_gain, alpha_w, alpha_v, _proxy, ok = _tune_gain_alpha_closed_form(
#                     e=e, fc_in=fc_in, e_conv=e_conv, patch=patch,
#                     gain_init=gain, alpha_w_init=1.0, alpha_v_init=1.0,
#                     alpha_min=1e-3, gain_min=1e-6
#                 )
#             else:
#                 tuned_gain = gain
#                 # t6a = t6b = t6

#             # if (i % 128) == 0:
#             #     print(f"[ep{epoch_no} b{batch_no} i{i}] proxy={_proxy:.2e} "
#             #         f"L={tuned_gain:.2e} aw={float(alpha_w):.2e} av={float(alpha_v):.2e} ok={ok}")

#             # if i == 0:  # log once per sample-loop
#             #     err2   = float((e.t() @ e).item())
#             #     fc_norm= float(fc_in.norm().item())
#             #     d_fc   = (alpha_w * tuned_gain) * (e @ fc_in.t())
#             #     d_fil  = (alpha_v * tuned_gain) * (e_conv @ patch.t())
#                 # print(f"[upd] ||e||^2={err2:.3g} ||fc_in||={fc_norm:.3g} "
#                 #     f"||d_fc||={float(d_fc.norm().item()):.3g} "
#                 #     f"||d_fil||={float(d_fil.norm().item()):.3g}")

#             # 8) weight updates
#             fc_w  = fc_w  + alpha_w * tuned_gain * (e @ fc_in.t())
#             fil_w = fil_w + alpha_v * tuned_gain * (e_conv @ patch.t())

#             # if torch.cuda.is_available(): torch.cuda.synchronize()
#             # t7 = time.time()

#             # print sparsely (first few samples of a batch)
#             # if (i < 2):   # print more often for a quick look
#                 # print(
#                 # f"[solve2] im2col={t1-t0:.4f}s, convMM={t2-t1:.4f}s, "
#                 # f"skip={t3-t2:.4f}s, act+gap={t4-t3:.4f}s, fc={t5-t4:.4f}s, "
#                 # f"backtoFCinput={t5a-t5:.4f}s,"
#                 # f"back+deriv={t6-t5a:.4f}s,"
#                 # f"tune={t6b-t6a:.4f}s, upd={t7-t6b:.4f}s"
#                 # )   

#     # reshape filter updates back to [F, C_in, kH, kW]
#     return fil_w.view_as(fil), fc_w, alpha_v, (alpha_v*tuned_gain).item(), e, slope

# ### normal per sample tuner ###
# def inc_solve_2_layer_conv_fc_acce(
#     epoch_no, batch_no, in_image, out_image,
#     ker, stri, slope,
#     pool_layer, fil, fc_wei,
#     fun_front, fun_after,
#     loop, stride, pad, gain, auto, use_skip,
#     skip_src=None, skip_stride=1
# ):
#     # reshape targets to [B, M, 1]
#     out_image = out_image.view(out_image.shape[0], out_image.shape[1], 1).to(DEVICE)
#     # flatten filters: fil_w [F, C_in*kH*kW]
#     fil_w = fil.view(fil.shape[0], -1).to(DEVICE)
#     fc_w  = fc_wei.to(DEVICE)

#     alpha_v = torch.tensor(1.0, device=DEVICE)
#     alpha_w = torch.tensor(1.0, device=DEVICE)

#     F, C_in, kH, kW = fil.shape
#     M, in_feat = fc_wei.shape

#     for _ in range(loop):
#         alpha_v.fill_(1.0)
#         alpha_w.fill_(1.0)

#         for i in range(out_image.shape[0]):
#             # 1) build im2col patch matrix [C_in*kH*kW, L]
#             patch = create_matrix_x(in_image[i:i+1].to(DEVICE), fil, stride, pad)[0]
#             y_true = out_image[i]  # [M,1]

#             # 2) conv pre-activation via matrix-multiply
#             conv_act = fil_w @ patch  # [F, L]

#             if use_skip:
#                 # ----- build the true ResNet identity skip -----
#                 assert skip_src is not None, "skip_src must be provided when use_skip=True"
#                 # a) grab X: the input of previous conv (conv 1) [C_in, H, W]
#                 X = skip_src[i:i+1].to(DEVICE)[0]          # [C_in, H, W]  (input to conv1)
                
#                 s = int(skip_stride) if isinstance(skip_stride, (int,)) else int(skip_stride)
#                 # b) spatial downsample if previous conv stride>1 → [C_in, H_out, W_out]
#                 if s > 1:
#                     X = X[:, ::s, ::s]

#                 C_in_prev = X.shape[0]
#                 # c) zero-pad channels to F if C_in != F → [F, H_out, W_out]
#                 if C_in_prev != F:
#                     diff      = F - C_in_prev
#                     pad_front = diff // 2
#                     pad_back  = diff - pad_front
#                     if pad_front > 0:
#                         X = torch.cat([X.new_zeros(pad_front, X.shape[1], X.shape[2]), X], dim=0)
#                     if pad_back > 0:
#                         X = torch.cat([X, X.new_zeros(pad_back, X.shape[1], X.shape[2])], dim=0)

#                     # # pad = (W_l, W_r, H_t, H_b, C_front, C_back)
#                     # X = f.pad(X,
#                     #           pad=(0,0, 0,0, pad_front, pad_back),
#                     #           mode='constant', value=0)

#                 # d) flatten to [F, L] so it matches conv_act
#                 L = patch.shape[1]
#                 skip_vec = X.view(F, L)

#                 # print("------------skip_src:", skip_src[i].shape, "conv_act:", conv_act.shape, "skip_vec:", skip_vec.shape)

#                 # e) add element-wise
#                 conv_act = conv_act + skip_vec
#                 # ------------------------------------------------

#             # 3) apply activation
            # if fun_front is f.leaky_relu:
            #     conv_out = f.leaky_relu(conv_act, negative_slope=slope)  # slope passed in
            # else:
            #     conv_out = fun_front(conv_act)
#             conv_out_shape = conv_out.shape  # (F, L)

#             if in_feat == F:
#                 # we expect conv_out is [F, H_out*W_out], so reshape to [1,F,H_out,W_out]
#                 H_out = W_out = int(math.sqrt(conv_out_shape[1]))
                
#                 conv_4d = conv_out.view(1, F, H_out, W_out)
#                 pool_out = f.adaptive_avg_pool2d(conv_4d, (1,1))
#                 fc_in    = pool_out.view(F,1)  # [64,1]
#             else:
#                 # flatten for FC without adaptive average pooling
#                 fc_in = conv_out.view(-1,1) #[F*L,1]

#             # 4) FC forward + compute error
#             y_lin = fc_w @ fc_in

#             y_pred = fun_after(y_lin) # y shape = [10,1]
            
#             # if i == 0 and (batch_no % 50) == 0:
#                 # yp = y_pred.view(-1)
#                 # print(f"[yp] min={float(yp.min()):.3f} max={float(yp.max()):.3f} mean={float(yp.mean()):.3f}")

#             e = y_true - y_pred

#             # 5) backprop into FC‐inputs
#             e_fc = fc_w.t() @ e
#             if in_feat == F:
#                 # L = H_out * W_out  (we used sqrt to find H_out in forward)
#                 L = patch.shape[1]
#                 # e_fc is [F,1] = sum of gradients over L locations
#                 # so each location gets e_fc / L
#                 e_per_pos = e_fc / L              # [F,1]
#                 # now expand to [F, L] and flatten back to [F*L, 1]
#                 e_conv_out = e_per_pos.repeat(1, L).view(-1,1)
#             else:
#                 e_conv_out = e_fc.view(-1,1)

#             # 6) backprop through activation
#             # dot_value =  value of activation function used in forward pass
#             dot_value    = mf.derivative_fun(fun_front)(conv_act.flatten(), slope).view(-1, 1)
            
#             # if (i % 128) == 0:  # every 128th sample in the inner loop
#             #     dv = dot_value.view(-1)
#             #     dv_min  = float(dv.min())
#             #     dv_max  = float(dv.max())
#             #     dv_mean = float(dv.mean())
#             #     frac1   = float((dv == 1).float().mean())
#             #     if fun_front == f.leaky_relu:
#             #         frac_k = float((dv == slope).float().mean())
#             #         print(f"[dv] min={dv_min:.3g} max={dv_max:.3g} mean={dv_mean:.3g} frac1={frac1:.3f} frack={frac_k:.3f} k={slope}")
#             #     else:
#             #         frac0 = float((dv == 0).float().mean())
#             #         print(f"[dv] min={dv_min:.3g} max={dv_max:.3g} mean={dv_mean:.3g} frac1={frac1:.3f} frac0={frac0:.3f}")

#             e_conv_flat  = dot_value * e_conv_out
#             e_conv       = e_conv_flat.view(conv_out_shape)

#             # 7) adjustment of alpha and gain term
#             if auto:
#                 tuned_gain, alpha_w, alpha_v, _proxy, ok = _tune_gain_alpha(
#                     e=e, fc_in=fc_in, e_conv=e_conv, patch=patch,
#                     gain_init=gain, alpha_w_init=1.0, alpha_v_init=1.0
#                 )
#             else:
#                 tuned_gain = gain

#             # if (i % 128) == 0:
#             #     print(f"[ep{epoch_no} b{batch_no} i{i}] proxy={_proxy:.2e} "
#             #         f"L={tuned_gain:.2e} aw={float(alpha_w):.2e} av={float(alpha_v):.2e} ok={ok}")

#             # if i == 0:  # log once per sample-loop
#             #     err2   = float((e.t() @ e).item())
#             #     fc_norm= float(fc_in.norm().item())
#             #     d_fc   = (alpha_w * tuned_gain) * (e @ fc_in.t())
#             #     d_fil  = (alpha_v * tuned_gain) * (e_conv @ patch.t())
#                 # print(f"[upd] ||e||^2={err2:.3g} ||fc_in||={fc_norm:.3g} "
#                 #     f"||d_fc||={float(d_fc.norm().item()):.3g} "
#                 #     f"||d_fil||={float(d_fil.norm().item()):.3g}")

#             # 8) weight updates
#             fc_w  = fc_w  + alpha_w * tuned_gain * (e @ fc_in.t())
#             fil_w = fil_w + alpha_v * tuned_gain * (e_conv @ patch.t())

#     # reshape filter updates back to [F, C_in, kH, kW]
#     return fil_w.view_as(fil), fc_w, alpha_v, (alpha_v*tuned_gain).item(), e, slope

# ── public entrypoint ────────────────────────────────────────────────────────
def inc_train_resnet_e2e(
    model, batch_idx, epoch,
    x, y,
    ker, stri,
    pool_layer=None,
    epochs=200,
    gain=1e-3,
    use_skip=False,
    auto=True
):
    # 1) find the index of the very last conv layer in model.layers
    conv_idxs = [i for i,lay in enumerate(model.layers) if lay.name == 'conv']
    assert conv_idxs, "no conv layers!"
    conv_idx = conv_idxs[-1] 

    skip_src = None
    skip_stride = 1
    if use_skip:
        assert conv_idx > 0, "need at least two convs to use a residual block"
        prev_conv_idx = conv_idx - 1  # prev conv layer
        skip_stride = model.layers[prev_conv_idx].stride  # stride used on skip
        skip_src = model.forward_to_layer(x.float().to(DEVICE), prev_conv_idx)  # input to conv1

    # 2) gather its weights + the final fc
    Wv = model.layers[conv_idx].weights.weight.data
    Wc = model.layers[-1].weights.weight.data

    fun_front = model.layers[conv_idx].activations
    fun_after  = model.layers[-1].activations

    a = model.layers[conv_idx].slope if fun_front is f.leaky_relu else 0.0

    with torch.no_grad():
        # 3) forward up to *just before* that conv
        # t0 = time.time()
        xin = model.forward_to_layer(x.float().to(DEVICE), conv_idx)
        # if torch.cuda.is_available(): torch.cuda.synchronize()
        # t1 = time.time()

        # 4) one‐hot target
        y_oh = one_hot_embedding(y.long(), model.no_outputs).to(DEVICE).float()
        # y_oh = 2 * y_oh - 1

        # 5) call the same two‐layer solver, passing in conv‐pad/stride
        # t2 = time.time()
        fil_new, fc_new, _, _, _, a_new = inc_solve_2_layer_conv_fc_acce(
            epoch, batch_idx,
            xin, y_oh,
            ker, stri, 
            slope=(a if fun_front is f.leaky_relu else 0.0),
            pool_layer=pool_layer,
            fil=Wv, fc_wei=Wc,
            fun_front=fun_front, fun_after=fun_after,
            loop=1, 
            stride=model.layers[conv_idx].stride,
            pad=model.layers[conv_idx].padding,
            gain=gain * gain_schedule(epochs, epoch),
            auto=auto,
            use_skip=use_skip,
            skip_src=skip_src,
            skip_stride=skip_stride
        )
        # if torch.cuda.is_available(): torch.cuda.synchronize()
        # t3 = time.time()
        
        if fun_front is f.leaky_relu:
            model.layers[conv_idx].slope = float(a_new)

        # print(f"[inc_train_resnet_e2e] fwd_to_conv={t1-t0:.3f}s | solve2={t3-t2:.3f}s")

        # 6) write the new weights back
        model.layers[conv_idx].weights.weight.data.copy_(fil_new)
        model.layers[-1].weights.weight.data.copy_(fc_new)

    return fil_new, fc_new


# ═══════════════════════════════════════════════════════════════════════════════
# P1: Single backbone + multi-system training (OPT-1)
#     One backbone forward per batch → 7× fewer forward_to_layer calls
# ═══════════════════════════════════════════════════════════════════════════════

def train_all_resnet_systems(model, aux_classifiers, systems_config,
                             epoch_no, batch_no, x, y,
                             epochs, gain, auto=True):
    """
    Train all 7 systems with ONE backbone forward pass.

    model           : backbone (r6) with all 7 conv layers
    aux_classifiers : list of FC weight tensors (None for last → backbone FC)
    systems_config  : RESNET_SYSTEMS_CONFIG list of dicts
    """
    with torch.no_grad():
        cached_inputs = model.forward_cached(x)
        y_oh = one_hot_embedding(y.long(), model.no_outputs).to(DEVICE).float()

    fun_after = model.layers[-1].activations        # torch.sigmoid
    scheduled_gain = gain * gain_schedule(epochs, epoch_no)

    for k, cfg in enumerate(systems_config):
        conv_idx = cfg['conv_idx']
        use_skip = cfg['use_skip']
        layer    = model.layers[conv_idx]

        xin = cached_inputs[conv_idx]
        Wv  = layer.weights.weight.data

        if aux_classifiers[k] is not None:
            Wc = aux_classifiers[k]
        else:
            Wc = model.layers[-1].weights.weight.data

        fun_front = layer.activations
        a = layer.slope if fun_front is f.leaky_relu else 0.0

        skip_src    = None
        skip_stride = 1
        if use_skip:
            prev = conv_idx - 1
            skip_src    = cached_inputs[prev]
            skip_stride = model.layers[prev].stride

        with torch.no_grad():
            fil_new, fc_new, _, _, _, a_new = inc_solve_2_layer_conv_fc_acce(
                epoch_no, batch_no,
                xin, y_oh,
                ker=0, stri=0,
                slope=(a if fun_front is f.leaky_relu else 0.0),
                pool_layer=None,
                fil=Wv, fc_wei=Wc,
                fun_front=fun_front, fun_after=fun_after,
                loop=1,
                stride=layer.stride,
                pad=layer.padding,
                gain=scheduled_gain,
                auto=auto,
                use_skip=use_skip,
                skip_src=skip_src,
                skip_stride=skip_stride
            )

        if fun_front is f.leaky_relu:
            layer.slope = float(a_new)

        layer.weights.weight.data.copy_(fil_new)

        if aux_classifiers[k] is not None:
            aux_classifiers[k] = fc_new
        else:
            model.layers[-1].weights.weight.data.copy_(fc_new)

    return aux_classifiers
