import os
import torch
import numpy as np
import librosa
from mir_eval.separation import bss_eval_sources
from tqdm import tqdm
from config import Config
from dataset import find_files
import torch.nn as nn

# ------------------ 模型定义（与训练一致） ------------------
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

# ------------------ 评估函数 ------------------
def evaluate_model(model, test_files, config):
    model.eval()
    sdr_list, sir_list, sar_list, sdri_list = [], [], [], []
    with torch.no_grad():
        for path in tqdm(test_files, desc="Evaluating"):
            # 读取 MIR-1K 双声道 (左人声，右伴奏)
            audio, sr = librosa.load(path, sr=None, mono=False)
            if audio.ndim == 1:
                audio = np.stack([audio, audio])
            vocals_true = audio[0, :]
            acc_true = audio[1, :]
            if sr != config.sample_rate:
                vocals_true = librosa.resample(vocals_true, orig_sr=sr, target_sr=config.sample_rate)
                acc_true = librosa.resample(acc_true, orig_sr=sr, target_sr=config.sample_rate)

            mixture = vocals_true + acc_true
            mix_tensor = torch.FloatTensor(mixture).unsqueeze(0).unsqueeze(0).to(device)
            est = model(mix_tensor).squeeze(0).cpu().numpy()
            vocals_est = est[0]
            acc_est = est[1]

            # 对齐长度
            min_len = min(len(vocals_true), len(vocals_est))
            vocals_true = vocals_true[:min_len]
            acc_true = acc_true[:min_len]
            vocals_est = vocals_est[:min_len]
            acc_est = acc_est[:min_len]

            # BSS Eval
            ref = np.vstack([vocals_true, acc_true])
            est_sources = np.vstack([vocals_est, acc_est])
            mix_sources = np.vstack([mixture[:min_len], mixture[:min_len]])

            sdr_sep, sir_sep, sar_sep, _ = bss_eval_sources(ref, est_sources)
            sdr_mix, _, _, _ = bss_eval_sources(ref, mix_sources)

            sdr_list.append(sdr_sep)
            sir_list.append(sir_sep)
            sar_list.append(sar_sep)
            sdri_list.append(sdr_sep - sdr_mix)

    return np.mean(sdr_list), np.mean(sir_list), np.mean(sar_list), np.mean(sdri_list)

# ------------------ 主程序 ------------------
if __name__ == "__main__":
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    model = SimpleConvTasNet(config).to(device)
    model.load_state_dict(torch.load("best_model_se_mir1k.pth", map_location=device, weights_only=True))
    model.eval()
    print("模型加载成功！")

    # 准备测试文件
    test_files = []
    if os.path.isdir(config.test_audio_dir):
        test_files = find_files(config.test_audio_dir)
        if test_files:
            print(f"从 {config.test_audio_dir} 加载了 {len(test_files)} 个测试文件。")
    if not test_files:
        print("未找到独立测试集，将从训练集划分15%作为测试集。")
        all_files = find_files(config.train_audio_dir)
        num_test = max(1, int(len(all_files) * 0.15))
        test_files = all_files[-num_test:]  # 取最后15%

    print(f"测试集音频数量：{len(test_files)}")

    # 计算指标
    sdr, sir, sar, sdri = evaluate_model(model, test_files, config)

    # 输出结果
    print("\n" + "=" * 50)
    print("          模型最终评价指标 (MIR-1K)")
    print("=" * 50)
    print(f"平均 SDR  : {sdr:.2f} dB")
    print(f"平均 SIR  : {sir:.2f} dB")
    print(f"平均 SAR  : {sar:.2f} dB")
    print(f"平均 SDRi : {sdri:.2f} dB")
    print("=" * 50)