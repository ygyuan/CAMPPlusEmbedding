# Reverse Engineering of CAMPPlusEmbedding

<div align="center">
  <img src="https://arxiv.org/html/2407.04051v2/x1.png" alt="Description" width="35%" />
  <p><em>Supervised Speaker Embeddings (CAMPPlusEmbedding)</em></p>
</div>

CAMPPlusEmbedding was initially introduced in CosyVoice [[Paper]](https://arxiv.org/abs/2407.04051v2) [[Repo]](https://github.com/FunAudioLLM/CosyVoice), it is a Supervised Speaker Embedding based on the pre-trained CAMPPlus model. However, the authors have no intention to open-source the PyTorch implementation of the CAMPPlusEmbedding, and only plan to release an ONNX file. Additionally, users aiming to fine-tune CosyVoice must extract speaker embeddings offline, with the batch size restricted to 1, a process that is notably time-consuming (refer to [[cosyvoice/tools/extract_speech_token.py]](https://github.com/FunAudioLLM/CosyVoice/blob/main/tools/extract_embedding.py)).

This repository undertakes a reverse engineering of the CAMPPlusEmbedding, offering:
1. A pure PyTorch implementation of CAMPPlusEmbedding (see [[model.py]](https://git.woa.com/yougenyuan/CAMPPlusEmbedding/blob/main/campplus_embedding/model.py)), compatible with initializing weights from the released ONNX file (see [[utils.py::onnx2torch()]](https://git.woa.com/yougenyuan/CAMPPlusEmbedding/blob/main/campplus_embedding/utils.py)).
2. High-throughput (distributed) batch inference, achieving a ~790x speedup compared to the original inference pipeline in [[cosyvoice/tools/extract_embedding.py]](https://github.com/FunAudioLLM/CosyVoice/blob/main/tools/extract_embedding.py).
3. The capability to perform online speaker embeddings extraction during SpeechLLM training.

# Setup

```sh
pip install campplus_embedding
```

# Usage-1: Offline batch inference

```py
import campplus_embedding

tokenizer = campplus_embedding.load_model("speaker_embedding_v1").cuda()  # or "speaker_embedding_v1_25hz"

mels = []
wav_paths = ["campplus_embedding/assets/BAC009S0764W0121.wav", "campplus_embedding/assets/BAC009S0764W0122.wav"]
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
    print("feat: ", feat.unsqueeze(0), feat.unsqueeze(0).size())
    embedding = campplus_model(feat.unsqueeze(0))[0].flatten().tolist()
    print(embedding, len(embedding))

```

## 2.3 Performance Benchmark

|  Method  | Time cost on Aishell Test Set | Relative speed up | Miss Rate |
|:------:|:----------:|:--------------:|:-----:|
|  [[cosyvoice/tools/extract_speech_token.py]](https://github.com/FunAudioLLM/CosyVoice/blob/main/tools/extract_speech_token.py), cpu |   9 hours    |    ~         | ~ |
|  cpu, batchsize 1  |    1.5h    |    ~6x        | 0.01% |
|  4 gpus (3090), batchsize 1 per gpu  |   41s    |   ~790x         | 0.01% |

The miss rate represents the proportion of cosine similarity that are inconsistent between the inference predictions and the ONNX (batch=1) inference predictions.

# TODO

- [x] Usage-1: Offline batch inference
- [x] Usage-2: Distributed offline batch inference via command-line tools
- [x] Usage-3: Online speech code extraction
