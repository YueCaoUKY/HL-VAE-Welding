import torch
import torch.nn as nn
import torch.nn.functional as F


## additional network structures
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # Global Average Pooling
        self.max_pool = nn.AdaptiveMaxPool2d(1)  # Global Max Pooling

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Average Pooling
        avg_out = self.fc(self.avg_pool(x))
        # Max Pooling
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):  # Default kernel size is 7
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'Kernel size must be 3 or 7'
        padding = (kernel_size - 1) // 2  # Padding on both sides

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Along the channel axis
        avg_out = torch.mean(x, dim=1, keepdim=True)  # (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # (B, 1, H, W)
        x_cat = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)
        x_out = self.conv(x_cat)
        return self.sigmoid(x_out)

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_planes, ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.channel_attention(x)
        out = out * self.spatial_attention(out)
        return out
    
class ResidualVectorQuantizerEMA(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, D=2,
                 commitment_cost=0.25, decay=0.99, epsilon=1e-5):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.D = D
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon

        self.register_buffer('_embedding', torch.randn(num_embeddings, embedding_dim))
        self.register_buffer('_ema_cluster_size', torch.zeros(num_embeddings))
        self.register_buffer('_ema_w', torch.randn(num_embeddings, embedding_dim))

        self._embedding.uniform_(-1/num_embeddings, 1/num_embeddings)
        self._ema_w.copy_(self._embedding)

    def forward(self, inputs):
        # BCHW → BHWC
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        B, H, W, C = inputs.shape
        flat_inputs = inputs.view(-1, C)

        residual = flat_inputs
        quantized_sum = torch.zeros_like(flat_inputs)
        all_indices = []
        commit_loss = 0.0
        
        # Accumulate EMA statistics across all depths
        if self.training:
            batch_cluster_count = torch.zeros(self.num_embeddings, device=inputs.device)
            batch_cluster_sum = torch.zeros(self.num_embeddings, self.embedding_dim, device=inputs.device)

        for d in range(self.D):
            distances = (
                residual.pow(2).sum(1, keepdim=True)
                + self._embedding.pow(2).sum(1)
                - 2 * residual @ self._embedding.t()
            )

            indices = distances.argmin(dim=1)
            encodings = F.one_hot(indices, self.num_embeddings).float()

            e_k = encodings @ self._embedding
            quantized_sum = quantized_sum + e_k

            commit_loss += F.mse_loss(e_k.detach(), residual) / self.D

            residual = residual - e_k
            all_indices.append(indices.view(B, H, W))

            # Accumulate statistics (no decay yet!)
            if self.training:
                batch_cluster_count += encodings.sum(0)
                batch_cluster_sum += encodings.t() @ (flat_inputs - (quantized_sum - e_k)).detach()

        # Apply EMA update ONCE with accumulated statistics
        if self.training:
            self._ema_cluster_size.mul_(self.decay).add_(
                batch_cluster_count, alpha=1 - self.decay
            )
            self._ema_w.mul_(self.decay).add_(
                batch_cluster_sum, alpha=1 - self.decay
            )
            
            # Update codebook
            n = self._ema_cluster_size.sum()
            self._ema_cluster_size.add_(self.epsilon)\
                .div_(n + self.num_embeddings * self.epsilon)\
                .mul_(n)
            self._embedding.copy_(
                self._ema_w / self._ema_cluster_size.unsqueeze(1)
            )

        quantized = flat_inputs + (quantized_sum - flat_inputs).detach()
        quantized = quantized.view(B, H, W, C).permute(0, 3, 1, 2)

        return quantized, self.commitment_cost * commit_loss, all_indices

class HybridVAE(nn.Module):
    def __init__(self, 
                 latent_dim=5,
                 beta=6.0,
                 num_embeddings=512,
                 residual_embedding_dim=64,
                 commitment_cost=0.25,
                 decay=0.95):
        super(HybridVAE, self).__init__()
        self.k = int(1)
        self.latent_dim = latent_dim
        self.beta = beta
        self.num_embeddings = num_embeddings
        
        # ============ Shared Components (from β-TC-VAE) ============
        self.shared_encoder = nn.Sequential(
            nn.Conv2d(3, 32*self.k, kernel_size=3, padding=1),
            nn.BatchNorm2d(32*self.k),
            nn.ReLU(),
            nn.MaxPool2d(2),
            CBAM(32*self.k),

            nn.Conv2d(32*self.k, 64*self.k, kernel_size=3, padding=1),
            nn.BatchNorm2d(64*self.k),
            nn.ReLU(),
            nn.MaxPool2d(2),
            CBAM(64*self.k),

            nn.Conv2d(64*self.k, 128*self.k, kernel_size=3, padding=1),
            nn.BatchNorm2d(128*self.k),
            nn.ReLU(),
            nn.MaxPool2d(2),
            CBAM(128*self.k),

            nn.Conv2d(128*self.k, 256*self.k, kernel_size=3, padding=1),
            nn.BatchNorm2d(256*self.k),
            nn.ReLU(),
            nn.MaxPool2d(2),
            CBAM(256*self.k),
        )
        
        self.shared_decoder = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256*self.k, 128*self.k, kernel_size=3, padding=1),
            nn.BatchNorm2d(128*self.k),
            nn.ReLU(),
            CBAM(128*self.k),

            nn.Upsample(scale_factor=2),
            nn.Conv2d(128*self.k, 64*self.k, kernel_size=3, padding=1),
            nn.BatchNorm2d(64*self.k),
            nn.ReLU(),
            CBAM(64*self.k),

            nn.Upsample(scale_factor=2),
            nn.Conv2d(64*self.k, 32*self.k, kernel_size=3, padding=1),
            nn.BatchNorm2d(32*self.k),
            nn.ReLU(),
            CBAM(32*self.k),

            nn.Upsample(scale_factor=2),
            nn.Conv2d(32*self.k, 3, kernel_size=3, padding=1),
            nn.Tanh()
        )
        
        # ============ β-TC-VAE Heads (3-layer) ============
        # Encoder path: 16384 → 1024 → 128 → latent_dim
        self.fc_mu = nn.Sequential(
            nn.Linear(256 * 8 * 8, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )

        self.fc_logvar = nn.Sequential(
            nn.Linear(256 * 8 * 8, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )

        # Decoder path: latent_dim → 128 → 1024 → 16384
        self.fc_decode = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1024),
            nn.ReLU(),
            nn.Linear(1024, 256 * 8 * 8)
        )
        
        # self.fc_mu = nn.Linear(256*self.k * 8 * 8, latent_dim)  # Adjusted input for the new layer
        # self.fc_logvar = nn.Linear(256*self.k * 8 * 8, latent_dim)

        # # Decoder: Fully connected layer followed by upsampling and convolutional layers
        # self.decode = nn.Linear(latent_dim, 256*self.k * 8 * 8)

        # ============ RQ-VAE Components (IMAGE-SPACE) ============
        # MODIFIED: Residual encoder now takes 3-channel image input
        self.residual_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),  # 128→64
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 64→32
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 32→16
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.Conv2d(128, residual_embedding_dim, kernel_size=4, stride=2, padding=1),  # 16→8
            nn.BatchNorm2d(residual_embedding_dim),
            nn.ReLU()
        )
        
        self.vq = ResidualVectorQuantizerEMA(
            num_embeddings=num_embeddings,
            embedding_dim=residual_embedding_dim,
            D=2,
            commitment_cost=commitment_cost,
            decay=decay
        )
        
        # MODIFIED: Residual decoder now outputs 3-channel image
        self.residual_decoder = nn.Sequential(
            nn.ConvTranspose2d(residual_embedding_dim, 128, kernel_size=4, stride=2, padding=1),  # 8→16
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 16→32
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 32→64
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),  # 64→128
            nn.Tanh()  # Output in [-1, 1] range
        )
        
        # Track codebook usage
        self.register_buffer('code_usage_count', torch.zeros(num_embeddings))
        self.total_codes_seen = 0
        
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward_stage1(self, x):
        features = self.shared_encoder(x)
        features_flat = features.view(features.size(0), -1)
        
        mu = self.fc_mu(features_flat)
        logvar = self.fc_logvar(features_flat)
        z = self.reparameterize(mu, logvar)
        
        z_decode = self.fc_decode(z)
        z_decode = z_decode.view(-1, 256, 8, 8)
        recon = self.shared_decoder(z_decode)
        
        return recon, mu, logvar, features
    
    def forward_stage2(self, x):
        """
        MODIFIED: Now computes residuals in IMAGE SPACE instead of feature space
        """
        # ============ β-TC-VAE Path (frozen) ============
        with torch.no_grad():
            features_original = self.shared_encoder(x)
            features_flat = features_original.view(features_original.size(0), -1)
            
            mu = self.fc_mu(features_flat)
            logvar = self.fc_logvar(features_flat)
            z = self.reparameterize(mu, logvar)
            
            z_decode = self.fc_decode(z)
            z_decode_features = z_decode.view(-1, 256, 8, 8)
            
            # Get β-TC-VAE reconstruction in IMAGE space
            recon_betavae = self.shared_decoder(z_decode_features)  # [B, 3, 128, 128]
        
        # ============ MODIFIED: Compute Residual in IMAGE SPACE ============
        residual_image = x - recon_betavae  # [B, 3, 128, 128]
        
        # ============ RQ-VAE Path (trainable) ============
        # Encode image residual
        residual_encoded = self.residual_encoder(residual_image)  # [B, 64, 8, 8]
        
        # Quantize
        residual_quantized, vq_loss, encoding_indices = self.vq(residual_encoded)
        
        # Decode to image residual
        residual_decoded = self.residual_decoder(residual_quantized)  # [B, 3, 128, 128]
        
        # Track codebook usage (sum over both depths)
        if self.training:
            all_codes = torch.cat([idx.flatten() for idx in encoding_indices], dim=0)
            unique_codes, counts = torch.unique(all_codes, return_counts=True)
            for code, cnt in zip(unique_codes, counts):
                self.code_usage_count[code.item()] += cnt.item()
            self.total_codes_seen += all_codes.numel()
        
        # ============ MODIFIED: Combine in IMAGE SPACE ============
        recon_final = recon_betavae + residual_decoded  # Direct image addition
        
        return recon_final, vq_loss, mu, logvar, recon_betavae, encoding_indices, residual_image, residual_decoded
    
    def freeze_stage1(self):
        for param in self.shared_encoder.parameters():
            param.requires_grad = False
        for param in self.shared_decoder.parameters():
            param.requires_grad = False
        self.fc_mu.requires_grad_(False)
        self.fc_logvar.requires_grad_(False)
        self.fc_decode.requires_grad_(False)
        print("✓ Frozen: shared_encoder, shared_decoder, fc_mu, fc_logvar, fc_decode")
    
    def get_codebook_usage(self):
        """Get codebook usage statistics"""
        used_codes = torch.sum(self.code_usage_count > 0).item()
        usage_freq = self.code_usage_count.cpu().numpy()
        return used_codes, usage_freq
    
    def reset_code_usage_stats(self):
        """Reset code usage statistics"""
        self.code_usage_count.zero_()
        self.total_codes_seen = 0