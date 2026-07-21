import os
import glob
import random
import librosa
import numpy as np
import torch
from torch.utils.data import Dataset
from config import Config

def find_files(directory, ext="wav"):
    return sorted(glob.glob(os.path.join(directory, "**", f"*.{ext}"), recursive=True))

class MIR1KDataset(Dataset):
    """MIR-1K 数据集：左声道=人声，右声道=伴奏"""
    def __init__(self, file_list, config, training=True):
        self.file_list = file_list
        self.sr = config.sample_rate
        self.seg_len = int(config.segment * self.sr)
        self.training = training

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]
        try:
            audio, sr = librosa.load(path, sr=None, mono=False)
        except Exception:
            return self.__getitem__(random.randint(0, len(self)-1))

        if audio.ndim == 1:
            audio = np.stack([audio, audio])
        elif audio.shape[0] > 2:
            audio = audio[:2, :]

        vocals = audio[0, :]
        acc = audio[1, :]

        if sr != self.sr:
            vocals = librosa.resample(vocals, orig_sr=sr, target_sr=self.sr)
            acc = librosa.resample(acc, orig_sr=sr, target_sr=self.sr)

        # 增益增强
        if self.training:
            gain_v = 10 ** (random.uniform(-2.0, 2.0) / 20.0)
            gain_a = 10 ** (random.uniform(-2.0, 2.0) / 20.0)
        else:
            gain_v, gain_a = 1.0, 1.0

        vocals *= gain_v
        acc *= gain_a
        mixture = vocals + acc

        # 固定长度
        if len(mixture) < self.seg_len:
            pad = self.seg_len - len(mixture)
            mixture = np.pad(mixture, (0, pad))
            vocals = np.pad(vocals, (0, pad))
            acc = np.pad(acc, (0, pad))
        else:
            if self.training:
                start = random.randint(0, len(mixture) - self.seg_len)
            else:
                start = (len(mixture) - self.seg_len) // 2
            mixture = mixture[start:start+self.seg_len]
            vocals = vocals[start:start+self.seg_len]
            acc = acc[start:start+self.seg_len]

        return (torch.from_numpy(np.float32(mixture)),
                torch.from_numpy(np.float32(vocals)),
                torch.from_numpy(np.float32(acc)))