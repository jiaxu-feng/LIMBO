import torch
from torch.nn import functional as F
from models.layers.timelags import *
from torch import nn

def temp_CL_soft(z1, z2, timelag_L, timelag_R, num_nodes):
    B, T = z1.size(0), z1.size(1)
    if T == 1:
        return z1.new_tensor(0.)
    z = torch.cat([z1, z2], dim=1)  # B x 2T x C
    z = F.normalize(z, p=2, dim=-1)
    sim = torch.matmul(z, z.transpose(1, 2))  # B x 2T x 2T
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]    # B x 2T x (2T-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    t = torch.arange(T, device=z1.device)
    loss = torch.sum(logits[:,t]*timelag_L)
    loss += torch.sum(logits[:,T + t]*timelag_R)
    loss /= (2*B*T*num_nodes)
    return loss

def temporal_alignment(Z_P, Z_D, num_nodes, latent_dim):
    T, B, _ = Z_P.shape
    Z_P = Z_P.reshape(T, B, num_nodes, latent_dim)
    Z_D = Z_D.reshape(T, B, num_nodes, latent_dim)
    Z_P = Z_P.permute(1, 2, 0, 3)    # B x N x T x D
    Z_D = Z_D.permute(1, 2, 0, 3)
    Z_P = Z_P.reshape(B*num_nodes, T, latent_dim)
    Z_D = Z_D.reshape(B*num_nodes, T, latent_dim)

    lag = torch.tensor(timelag_sigmoid(T), device=Z_P.device).float()
    timelag_L, timelag_R = dup_matrix(lag)
    loss = temp_CL_soft(Z_P, Z_D, timelag_L, timelag_R, num_nodes)

    return loss

def limbo_alignment(phy_y_lst, phy_z, unk_z, phy_y_ori_lst, unk_z_ori_lst,
                    freq, num_nodes, unk_latent_dim, encoder):
    '''
    phy_y_lst:        T x B x N*D_phy
    phy_z:            T x B x N*D_unk
    unk_z:            T x B x N*D_unk
    phy_y_ori_lst:   (T//freq) x B x N*D_phy
    unk_z_ori_lst:   (T//freq) x B x N*D_unk
    '''
    T = len(phy_y_lst)
    B = phy_y_lst[0].size(0)
    num_exch = T // freq

    total_loss = 0.0

    for i in range(num_exch):
        # 1) build the “raw” context up to this exchange
        cutoff = (i + 1) * freq - 1
        raw_phy_y_lst = phy_y_lst[:cutoff] + [phy_y_ori_lst[i]]
        raw_phy_y = torch.stack(raw_phy_y_lst, dim=0)  
        # encode and reshape
        raw_phy_z_i = encoder(raw_phy_y)[-1].reshape(B * num_nodes, unk_latent_dim)
        raw_unk_z_i = unk_z_ori_lst[i].reshape(B * num_nodes, unk_latent_dim)

        # 2) get the “new” latents right after the exchange
        new_phy_z_i = phy_z[cutoff].reshape(B * num_nodes, unk_latent_dim)
        new_unk_z_i = unk_z[cutoff].reshape(B * num_nodes, unk_latent_dim)

        # 3) cosine‐similarities ∈ [-1,1]
        raw_sim = F.cosine_similarity(raw_phy_z_i, raw_unk_z_i, dim=-1)
        new_sim = F.cosine_similarity(new_phy_z_i, new_unk_z_i, dim=-1)

        delta = new_sim - raw_sim
        target = torch.ones_like(delta)
        # loss_i = F.binary_cross_entropy_with_logits(delta, target, reduction='mean')

        loss_i = F.softplus(raw_sim - new_sim).mean()
        total_loss += loss_i

    # average across all exchanges
    total_loss /= num_exch
    return total_loss
