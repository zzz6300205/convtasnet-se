import torch
import torch.nn as nn
import librosa
import soundfile as sf
import numpy as np
from scipy.signal import stft, istft

# ===================== 模型定义（与训练完全一致） =====================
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

class SimpleConvTasNet(nn.Module):
    def __init__(self, num_sources=2, enc_kernel_size=16, enc_stride=8,
                 enc_num_feats=512, msk_hidden_feats=512, msk_num_layers=8,
                 msk_num_stacks=3, msk_kernel_size=3, use_se=True):
        super().__init__()
        self.num_sources = num_sources
        self.enc_feats = enc_num_feats
        self.enc_kernel = enc_kernel_size

        self.encoder = nn.Conv1d(1, enc_num_feats, enc_kernel_size,
                                 stride=enc_stride, padding=enc_kernel_size // 2)
        layers = []
        in_ch = enc_num_feats
        hid_ch = msk_hidden_feats
        for s in range(msk_num_stacks):
            for l in range(msk_num_layers):
                dilation = 2 ** l
                layers.append(
                    nn.Sequential(
                        nn.Conv1d(in_ch if (s == 0 and l == 0) else hid_ch, hid_ch,
                                  msk_kernel_size, dilation=dilation,
                                  padding=(msk_kernel_size - 1) // 2 * dilation),
                        nn.BatchNorm1d(hid_ch),
                        nn.ReLU()
                    )
                )
        self.tcn = nn.Sequential(*layers)
        mask_out = enc_num_feats * num_sources
        self.mask_conv = nn.Conv1d(hid_ch, mask_out, 1)

        self.use_se = use_se
        if use_se:
            self.se = SELayer(mask_out)

        self.decoder = nn.ConvTranspose1d(enc_num_feats, 1, enc_kernel_size,
                                          stride=enc_stride, padding=enc_kernel_size // 2)

    def forward(self, x):
        enc = self.encoder(x)                     # (B, C, T)
        feats = self.tcn(enc)                     # (B, H, T)
        mask = self.mask_conv(feats)              # (B, C*2, T)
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

# ===================== 分离函数（含维纳滤波） =====================
def separate_with_wiener(model, input_wav, out_vocals="vocals.wav",
                         out_acc="acc_wiener.wav", sample_rate=16000,
                         alpha=1.5, beta=0.01, swap_channels=False):
    """
    分离人声和伴奏，并对伴奏应用维纳滤波。
    swap_channels: 若发现人声/伴奏通道反了，则设为 True。
    """
    # 加载音频（单声道，采样率 16kHz）
    audio, _ = librosa.load(input_wav, sr=sample_rate, mono=True)
    mix = torch.FloatTensor(audio).unsqueeze(0).unsqueeze(0).to(device)

    # 模型推理
    with torch.no_grad():
        est = model(mix).squeeze(0).cpu().numpy()  # (2, T)

    # 可选交换声道
    if swap_channels:
        est = est[::-1, :]
        print("声道已交换：est[0] -> 人声，est[1] -> 伴奏")

    vocals_raw = est[0]
    acc_raw = est[1]

    # 维纳滤波
    n_fft = 1024
    hop_len = 256
    f, t, Z_acc = stft(acc_raw, nperseg=n_fft, noverlap=n_fft - hop_len)
    _, _, Z_voc = stft(vocals_raw, nperseg=n_fft, noverlap=n_fft - hop_len)

    P_acc = np.abs(Z_acc) ** 2 + 1e-8
    P_voc = np.abs(Z_voc) ** 2 * alpha

    gain = P_acc / (P_acc + P_voc)
    gain = np.maximum(gain, beta)

    Z_clean = Z_acc * gain
    _, acc_clean = istft(Z_clean, nperseg=n_fft, noverlap=n_fft - hop_len)

    # 归一化并保存
    for arr, fname in [(vocals_raw, out_vocals), (acc_clean, out_acc)]:
        peak = np.max(np.abs(arr))
        if peak > 0:
            arr = arr / peak * 0.95
        sf.write(fname, arr, sample_rate)

    print(f"分离完成！\n人声 -> {out_vocals}\n维纳滤波伴奏 -> {out_acc}")

# ===================== 主程序 =====================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    model = SimpleConvTasNet(
        num_sources=2,
        enc_kernel_size=16,
        enc_stride=8,
        enc_num_feats=512,
        msk_hidden_feats=512,
        msk_num_layers=8,
        msk_num_stacks=3,
        msk_kernel_size=3,
        use_se=True
    ).to(device)

    model.load_state_dict(torch.load("best_model_se_mir1k.pth", map_location=device, weights_only=True))
    model.eval()
    print("模型加载成功！")

    # 分离外部歌曲 mix.wav
    separate_with_wiener(
        model,
        input_wav="mix.wav",                # 你的外部混合音频
        out_vocals="vocals_external.wav",
        out_acc="acc_external_wiener.wav",
        sample_rate=16000,
        alpha=3,                          # 去人声强度，可适当调整
        swap_channels=False                 # 如果发现声道反了，改为 True
    )