#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright [2024-09-27] <sxc19@mails.tsinghua.edu.cn, Xingchen Song>

import os
import onnxruntime
import numpy as np
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
from sklearn.metrics.pairwise import cosine_similarity

# Load additional modules
from modules.campplus.DTDNN import CAMPPlus
campplus_ckpt_path="/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/seed-vc/campplus_cn_common.bin"
campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
campplus_model.eval()

print("=========onnx===============")
option = onnxruntime.SessionOptions()
option.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
option.intra_op_num_threads = 1
providers = ["CPUExecutionProvider"]
campplus_ort_path = "/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/CosyVoice/pretrained_models/CosyVoice-300M-25Hz/campplus.onnx"
ort_session = onnxruntime.InferenceSession(campplus_ort_path, sess_options=option, providers=providers)

mels = []
wav_paths = ["/nlp_group/tts/v3/wavs/youshengshu_org_v3_uvr5_diyi_seg/R1v9001SaN5r47SYAG/R1v9001SaN5r47SYAG_0326.wav", "/nlp_group/tts/v3/wavs/youshengshu_org_v3_uvr5_diyi_seg/R1v9002jVYiZ0qJOyY/R1v9002jVYiZ0qJOyY_0029.wav"]

for wav_path in wav_paths:
    audio, sample_rate = torchaudio.load(wav_path)
    # 如果采样率不是16000Hz，则进行重采样
    if sample_rate != 16000:
        audio = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(audio)
    feat = kaldi.fbank(audio,
                       num_mel_bins=80,
                       dither=0,
                       sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    mels.append(feat)
    # print("feat: ", feat.unsqueeze(0), feat.unsqueeze(0).size())
    embedding = campplus_model(feat.unsqueeze(0))[0].flatten().tolist()
    # print(embedding, len(embedding))


    ort_embedding = ort_session.run(None, {ort_session.get_inputs()[0].name: feat.unsqueeze(dim=0).cpu().numpy()})[0].flatten().tolist() 
    print(ort_embedding, len(ort_embedding))

    cos_sim = cosine_similarity([embedding, ort_embedding])
    print("cos_sim: ", cos_sim) 
