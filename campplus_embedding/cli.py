# Copyright (c) 2024 Tsinghua Univ. (authors: Xingchen Song)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" Example Usage
cpu:

campplus_embedding --wav_scp xxx.scp \
            --device "cpu" \
            --output_dir "./" \
            --batch_size 1

gpu:

torchrun --nproc_per_node=8 --nnodes=1 \
     --rdzv_id=2024 --rdzv_backend="c10d" --rdzv_endpoint="localhost:0" \
    `which campplus_embedding` --wav_scp xxx.scp \
                --device "cuda" \
                --output_dir "./" \
                --batch_size 1

"""


import os
import json
import argparse
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from tqdm import tqdm
import torchaudio.compliance.kaldi as kaldi

import campplus_embedding


class AudioDataset(Dataset):
    def __init__(self, wav_scp):
        self.data = []
        self.keys = []

        with open(wav_scp, 'r', encoding='utf-8') as f:
            for line in f:
                key, file_path = line.strip().split()
                self.data.append(file_path)
                self.keys.append(key)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        file_path = self.data[idx]
        key = self.keys[idx]
        audio = campplus_embedding.load_audio(file_path)
        if audio.shape[0] / 16000 > 30:
            print(f'do not support extract speech token for audio longer than 30s, file_path: {file_path}')
            feat = torch.zeros(1, 80)
        else:
            feat = kaldi.fbank(audio, num_mel_bins=80, dither=0, sample_frequency=16000)
            feat = feat - feat.mean(dim=0, keepdim=True)
            feat = feat.permute(1, 0)
        return key, feat


def collate_fn(batch):
    keys = [item[0] for item in batch]
    feats = [item[1] for item in batch]
    feats, feats_lens = campplus_embedding.padding(feats)
    return keys, feats, feats_lens


def init_distributed():
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ.get('RANK', 0))
    print('Inference on multiple gpus, this gpu {}'.format(local_rank) +
          ', rank {}, world_size {}'.format(rank, world_size))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    return world_size, local_rank, rank


def get_args():
    parser = argparse.ArgumentParser(description='extract speech code')
    parser.add_argument('--model', required=True, type=str, choices=["speaker_embedding_v1", "speaker_embedding_v1_25hz"], help='model version')
    parser.add_argument('--wav_scp', required=True, type=str, help='each line contains `wav_name wav_path`')
    parser.add_argument('--device', required=True, type=str, choices=["cuda", "cpu"], help='device for inference')
    parser.add_argument('--output_dir', required=True, type=str, help='dir to save result')
    # parser.add_argument('--batch_size', required=True, type=int, help='batch size (per-device) for inference')
    parser.add_argument('--num_workers', type=int, default=4, help='workers for dataloader')
    parser.add_argument('--prefetch', type=int, default=5, help='prefetch for dataloader')
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.device == "cuda":
        assert (torch.cuda.is_available())
        world_size, local_rank, rank = init_distributed()
    else:
        world_size, local_rank, rank = 1, 0, 0

    device = torch.device(args.device)
    model = campplus_embedding.load_model(args.model)
    model.eval()
    model.to(device)
    dataset = AudioDataset(args.wav_scp)

    if args.device == "cuda":
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    else:
        sampler = None

    batch_size = 1
    dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                            shuffle=False, num_workers=args.num_workers,
                            prefetch_factor=args.prefetch, collate_fn=collate_fn)

    total_steps = len(dataset)

    if rank == 0:
        progress_bar = tqdm(total=total_steps, desc="Processing", unit="wavs")

    writer = open(f"{args.output_dir}/part_{rank + 1}_of_{world_size}", "w")
    for keys, feats, feats_lens in dataloader:
        # print("keys: ", keys, " feats: ", feats.size(), " feats_lens: ", feats_lens)
        embeddings = model(feats.to(device))
        for i, k in enumerate(keys):
            embedding = embeddings[i].tolist()
            writer.write(
                json.dumps({"key": k, "embedding": embedding}, ensure_ascii=False) + "\n")
        if rank == 0:
            progress_bar.update(world_size * len(keys))

    if rank == 0:
        progress_bar.close()
    writer.close()
    if args.device == "cuda":
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
