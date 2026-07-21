import os
import torch

class Config:
    # ─── 数据路径 ─────────────────────────────
    data_root = "./MIR-1K"

    _train_candidates = ["Wavfile", "wavfile", "WavFile", "Train"]
    _test_candidates = ["UndividedWavfile", "undividedwavfile", "Test"]

    @staticmethod
    def _find_dir(root, possible_names):
        for name in possible_names:
            full = os.path.join(root, name)
            if os.path.isdir(full):
                return full
        return None

    train_audio_dir = _find_dir(data_root, _train_candidates)
    test_audio_dir  = _find_dir(data_root, _test_candidates)

    if train_audio_dir is None:
        train_audio_dir = os.path.join(data_root, "Wavfile")
    if test_audio_dir is None:
        test_audio_dir = os.path.join(data_root, "UndividedWavfile")

    # ─── 音频参数 ─────────────────────────────
    sample_rate = 16000
    segment = 3.0               # 3 秒片段，显存友好

    # ─── 训练超参数 ───────────────────────────
    batch_size = 2
    epochs = 200
    lr = 2e-5                 # 更稳定的学习率
    num_workers = 6
    valid_split = 0.1

    # ─── 模型参数 ─────────────────────────────
    num_sources = 2
    enc_kernel_size = 16
    enc_stride = 8
    enc_num_feats = 512
    msk_hidden_feats = 512
    msk_num_layers = 8
    msk_num_stacks = 3
    msk_kernel_size = 3
    use_se = True               # SE 注意力开启
    use_mhsa = False

    # ─── 系统与保存 ───────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_path = "./best_model_se_mir1k.pth"
    log_interval = 50

    @classmethod
    def print_paths(cls):
        print(f"Training data dir: {cls.train_audio_dir}")
        print(f"Testing data dir:  {cls.test_audio_dir}")