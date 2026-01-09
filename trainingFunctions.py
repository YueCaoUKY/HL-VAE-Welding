import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.models
import torchvision.utils as vutils

import matplotlib.pyplot as plt



class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super(VGGPerceptualLoss, self).__init__()
        vgg = torchvision.models.vgg16(pretrained=True).features
        self.feature_extractor = nn.Sequential()
        
        # Use features up to conv3_3 (layer 15)
        for i in range(16):
            self.feature_extractor.add_module(str(i), vgg[i])
        
        # Freeze parameters
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        self.feature_extractor.eval()
        
    def forward(self, x, y):
        # Normalize from [-1,1] to [0,1] then to ImageNet stats
        x = (x + 1) / 2
        y = (y + 1) / 2
        
        # Normalize to ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(x.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(x.device)
        
        x = (x - mean) / std
        y = (y - mean) / std
        
        x_features = self.feature_extractor(x)
        y_features = self.feature_extractor(y)
        
        return F.mse_loss(x_features, y_features)

def plot_codebook_usage(model, save_dir, epoch):
    """Plot codebook usage statistics"""
    used_codes, usage_freq = model.get_codebook_usage()
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.bar(range(len(usage_freq)), usage_freq)
    plt.title(f'Codebook Usage - Epoch {epoch}\nUsed codes: {used_codes}/{len(usage_freq)}')
    plt.xlabel('Code Index')
    plt.ylabel('Usage Count')
    
    plt.subplot(1, 2, 2)
    active_usage = usage_freq[usage_freq > 0]
    if len(active_usage) > 0:
        plt.hist(active_usage, bins=min(50, len(active_usage)))
        plt.title(f'Distribution of Active Code Usage')
        plt.xlabel('Usage Count')
        plt.ylabel('Number of Codes')
    else:
        plt.text(0.5, 0.5, 'No active codes', ha='center', va='center', 
                transform=plt.gca().transAxes)
        plt.title('Distribution of Active Code Usage')
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/codebook_usage_epoch_{epoch}.png")
    plt.close()


def save_reconstruction_comparison(original, recon, save_path, nrow=8):
    """Save original and reconstruction comparison"""
    comparison = torch.cat([original, recon])
    vutils.save_image(comparison, save_path, nrow=nrow, normalize=True)

# beta-tc-vae loss
def log_density_gaussian(z, mu, log_var):
    """
    Computes the log probability density of the given samples z
    under a Gaussian distribution with parameters mu and log_var.
    """
    normalization = -0.5 * (np.log(2 * np.pi) + log_var)
    inv_var = torch.exp(-log_var)
    log_density = normalization - 0.5 * ((z - mu) ** 2 * inv_var)
    return log_density


# def compute_loss_btcvae(recon_x, x, mu, logvar, z, M_N, 
#                         alpha=1.0, beta=6.0, gamma=1.0, 
#                         num_iter=0, anneal_steps=10000):  
#     """
#     Compute β-TC-VAE loss with proper TC decomposition
#     Adapted from loss_function() to maintain interface compatibility
    
#     Args:
#         use_simplified: If True, use simplified β-VAE loss (KL as TC)
#                        If False, use full TC decomposition with importance weighting
#     """
#     batch_size = x.size(0)
#     latent_dim = z.size(1)
    
#     # Reconstruction loss (same for both modes)
#     recon_loss = F.mse_loss(recon_x, x, reduction='sum') / (batch_size)
    
#     # Log densities
#     log_q_zx = log_density_gaussian(z, mu, logvar).sum(dim=1)
    
#     zeros = torch.zeros_like(z)
#     log_p_z = log_density_gaussian(z, zeros, zeros).sum(dim=1)
    
#     # Compute matrix of log q(z) for minibatch weighted sampling
#     mat_log_q_z = log_density_gaussian(
#         z.view(batch_size, 1, latent_dim),
#         mu.view(1, batch_size, latent_dim),
#         logvar.view(1, batch_size, latent_dim)
#     )
    
#     # Importance weights for minibatch weighted sampling
#     # Reference: https://github.com/YannDubs/disentangling-vae
#     dataset_size = (1 / M_N) * batch_size
#     strat_weight = (dataset_size - batch_size + 1) / (dataset_size * (batch_size - 1))
#     importance_weights = torch.Tensor(batch_size, batch_size).fill_(1 / (batch_size - 1)).to(x.device)
#     importance_weights.view(-1)[::batch_size] = 1 / dataset_size
#     importance_weights.view(-1)[1::batch_size] = strat_weight
#     importance_weights[batch_size - 2, 0] = strat_weight
#     log_importance_weights = importance_weights.log()
    
#     mat_log_q_z += log_importance_weights.view(batch_size, batch_size, 1)
    
#     # Compute TC decomposition
#     log_q_z = torch.logsumexp(mat_log_q_z.sum(2), dim=1, keepdim=False)
#     log_prod_q_z = torch.logsumexp(mat_log_q_z, dim=1, keepdim=False).sum(1)
    
#     mi_loss = (log_q_zx - log_q_z).mean()
#     tc_loss = (log_q_z - log_prod_q_z).mean()
#     kld_loss = (log_prod_q_z - log_p_z).mean()
    
#     # Annealing for KLD
#     anneal_rate = min(0 + 1 * num_iter / anneal_steps, 1)
    
#     # Total loss
#     total_loss = recon_loss / batch_size + \
#                     alpha * mi_loss + \
#                     M_N * (beta * tc_loss + anneal_rate * gamma * kld_loss)

#     # Return in the same format as before for compatibility
#     return total_loss, recon_loss, kld_loss, tc_loss


def compute_loss_btcvae(recon_x, x, mu, logvar, z, M_N, 
                        alpha=1.0, beta=6.0, gamma=1.0, 
                        num_iter=0, anneal_steps=10000):
    """
    Compute β-TC-VAE loss
    """
    # Reconstruction loss
    recon_loss = F.mse_loss(recon_x, x, reduction='sum') / x.size(0)
    
    # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    
    # Total Correlation (TC) - approximated as KL in standard β-VAE
    tc_loss = kl_loss  # Simplified TC as KL for β-TC-VAE
    
    # Total loss: Reconstruction + β * TC
    total_loss = recon_loss + beta * tc_loss
    
    return total_loss, recon_loss, kl_loss, tc_loss

