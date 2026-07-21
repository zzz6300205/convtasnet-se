import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import soundfile as sf
import mir_eval
import librosa
import matplotlib.pyplot as plt
from tqdm import tqdm
from config import Config
from dataset import MIR1KDataset, find_files

# ------------------ SE 注意力 ------------------
class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

# ------------------ Conv-TasNet + SE ------------------
class SimpleConvTasNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_sources = config.num_sources
        self.enc_feats = config.enc_num_feats
        self.enc_stride = config.enc_stride
        self.enc_kernel = config.enc_kernel_size

        self.encoder = nn.Conv1d(1, self.enc_feats, self.enc_kernel,
                                 stride=self.enc_stride,
                                 padding=self.enc_kernel // 2)
        # TCN
        layers = []
        in_ch = self.enc_feats
        hid_ch = config.msk_hidden_feats
        for s in range(config.msk_num_stacks):
            for l in range(config.msk_num_layers):
                dilation = 2 ** l
                layers.append(
                    nn.Sequential(
                        nn.Conv1d(in_ch if (s==0 and l==0) else hid_ch, hid_ch,
                                  config.msk_kernel_size, dilation=dilation,
                                  padding=(config.msk_kernel_size-1)//2 * dilation),
                        nn.BatchNorm1d(hid_ch),
                        nn.ReLU()
                    )
                )
        self.tcn = nn.Sequential(*layers)
        mask_out = self.enc_feats * config.num_sources
        self.mask_conv = nn.Conv1d(hid_ch, mask_out, 1)

        self.use_se = config.use_se
        if self.use_se:
            self.se = SELayer(mask_out)

        self.decoder = nn.ConvTranspose1d(self.enc_feats, 1, self.enc_kernel,
                                          stride=self.enc_stride,
                                          padding=self.enc_kernel // 2)

    def forward(self, x):
        enc = self.encoder(x)
        feats = self.tcn(enc)
        mask = self.mask_conv(feats)
        if self.use_se:
            mask = self.se(mask)
        mask = mask.view(-1, self.num_sources, self.enc_feats, mask.shape[-1])
        B, _, T_enc = enc.shape
        enc_expanded = enc.unsqueeze(1).expand(-1, self.num_sources, -1, -1)
        masked = enc_expanded * mask
        masked = masked.reshape(B * self.num_sources, self.enc_feats, T_enc)
        output = self.decoder(masked)
        output = output.view(B, self.num_sources, -1)
        return output

# ------------------ 损失函数 ------------------
def si_snr_loss(est, ref, eps=1e-8):
    ref = ref - torch.mean(ref, dim=-1, keepdim=True)
    est = est - torch.mean(est, dim=-1, keepdim=True)
    ref_pow = torch.sum(ref ** 2, dim=-1, keepdim=True) + eps
    scale = torch.sum(est * ref, dim=-1, keepdim=True) / ref_pow
    s_target = scale * ref
    e_noise = est - s_target
    si_snr = 10 * torch.log10((s_target.pow(2).sum(-1)+eps) / (e_noise.pow(2).sum(-1)+eps))
    return -torch.mean(si_snr)

# ------------------ 训练/验证/测试 ------------------
def train_epoch(model, loader, optimizer, config):
    model.train()
    total_loss = 0.0
    for batch_idx, (mix, vocals, acc) in enumerate(tqdm(loader, desc="Train", leave=False)):
        mix = mix.unsqueeze(1).to(config.device)
        srcs = torch.stack([vocals, acc], dim=1).to(config.device)
        optimizer.zero_grad()
        est = model(mix)
        loss = si_snr_loss(est[:,0,:], srcs[:,0,:]) + si_snr_loss(est[:,1,:], srcs[:,1,:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item()
        if batch_idx % config.log_interval == 0:
            tqdm.write(f"Train Step {batch_idx}, Loss: {loss.item():.4f}")
    return total_loss / len(loader)

@torch.no_grad()
def validate(model, loader, config):
    model.eval()
    total_si_snr = 0.0
    for mix, vocals, acc in tqdm(loader, desc="Valid", leave=False):
        mix = mix.unsqueeze(1).to(config.device)
        srcs = torch.stack([vocals, acc], dim=1).to(config.device)
        est = model(mix)
        loss_v = si_snr_loss(est[:,0,:], srcs[:,0,:])
        loss_a = si_snr_loss(est[:,1,:], srcs[:,1,:])
        total_si_snr += (-loss_v.item() - loss_a.item()) / 2.0
    return total_si_snr / len(loader)

@torch.no_grad()
def test_sdr(model, test_files, config):
    model.eval()
    sdri_vocals, sdri_acc = [], []
    for path in tqdm(test_files, desc="Test"):
        audio, sr = librosa.load(path, sr=None, mono=False)
        if audio.ndim == 1: audio = np.stack([audio, audio])
        v = audio[0, :]; a = audio[1, :]
        if sr != config.sample_rate:
            v = librosa.resample(v, orig_sr=sr, target_sr=config.sample_rate)
            a = librosa.resample(a, orig_sr=sr, target_sr=config.sample_rate)
        mix = v + a
        est = model(torch.FloatTensor(mix).unsqueeze(0).unsqueeze(0).to(config.device)).squeeze(0).cpu().numpy()
        sdr_mix, _, _, _ = mir_eval.separation.bss_eval_sources(np.vstack([v, a]), np.vstack([mix, mix]))
        sdr_sep, _, _, _ = mir_eval.separation.bss_eval_sources(np.vstack([v, a]), np.vstack([est[0], est[1]]))
        sdri_vocals.append(sdr_sep[0]-sdr_mix[0])
        sdri_acc.append(sdr_sep[1]-sdr_mix[1])
    print(f"\nAverage SDRi on {len(test_files)} files:")
    print(f"  Vocals:        {np.mean(sdri_vocals):.2f} dB")
    print(f"  Accompaniment: {np.mean(sdri_acc):.2f} dB")

# ------------------ 主函数 ------------------
def main():
    config = Config()
    print(f"Using device: {config.device}")
    config.print_paths()

    all_train_files = find_files(config.train_audio_dir)
    if len(all_train_files) == 0:
        raise RuntimeError(f"No audio files found in {config.train_audio_dir}")
    print(f"Total training audio files: {len(all_train_files)}")

    # 测试集处理
    test_files = []
    if config.test_audio_dir and os.path.isdir(config.test_audio_dir):
        test_files = find_files(config.test_audio_dir)
        if test_files:
            print(f"Found {len(test_files)} test files from {config.test_audio_dir}")
    if not test_files:
        print("No test directory, splitting 15% from training as test set.")
        num_test = max(1, int(len(all_train_files) * 0.15))
        num_train_val = len(all_train_files) - num_test
        train_val_files, test_files = random_split(
            all_train_files, [num_train_val, num_test],
            generator=torch.Generator().manual_seed(123)
        )
        test_files = list(test_files)
        all_train_files = list(train_val_files)

    num_val = max(1, int(len(all_train_files) * config.valid_split))
    num_train = len(all_train_files) - num_val
    train_files, val_files = random_split(
        all_train_files, [num_train, num_val],
        generator=torch.Generator().manual_seed(42)
    )
    train_files, val_files = list(train_files), list(val_files)
    print(f"Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

    train_dataset = MIR1KDataset(train_files, config, training=True)
    val_dataset   = MIR1KDataset(val_files, config, training=False)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.num_workers, drop_last=True)
    val_loader   = DataLoader(val_dataset, batch_size=config.batch_size,
                              shuffle=False, num_workers=config.num_workers)

    model = SimpleConvTasNet(config).to(config.device)
    optimizer = optim.Adam(model.parameters(), lr=config.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                     factor=0.5, patience=5, verbose=True)

    ckpt_path = "latest_se_mir1k.pth"
    start_epoch = 1
    best_val = -float('inf')
    train_losses, val_snrs = [], []
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=config.device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_val = ckpt.get('best_val', -float('inf'))
        train_losses = ckpt.get('train_losses', [])
        val_snrs = ckpt.get('val_snrs', [])

    for epoch in range(start_epoch, config.epochs+1):
        print(f"\nEpoch {epoch}/{config.epochs}")
        train_loss = train_epoch(model, train_loader, optimizer, config)
        val_snr = validate(model, val_loader, config)
        print(f"Train Loss: {train_loss:.4f} | Val SI-SNR: {val_snr:.2f} dB")
        scheduler.step(val_snr)

        train_losses.append(train_loss)
        val_snrs.append(val_snr)

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val': best_val,
            'train_losses': train_losses,
            'val_snrs': val_snrs,
        }, ckpt_path)

        if val_snr > best_val:
            best_val = val_snr
            torch.save(model.state_dict(), config.save_path)
            print(f"Best model saved with SI-SNR: {val_snr:.2f} dB")

    # 绘图
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1); plt.plot(train_losses); plt.title('Train Loss'); plt.grid()
    plt.subplot(1,2,2); plt.plot(val_snrs, color='orange'); plt.title('Val SI-SNR'); plt.grid()
    plt.tight_layout(); plt.savefig("training_curve_se_mir1k.png", dpi=150); plt.close()
    print("训练曲线已保存")

    # 测试
    if test_files:
        model.load_state_dict(torch.load(config.save_path, map_location=config.device, weights_only=True))
        test_sdr(model, test_files, config)

if __name__ == "__main__":
    main()