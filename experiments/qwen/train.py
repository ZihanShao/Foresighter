"""Fine-tune a user-selected model. Requires torchrun on eight GPUs."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=["base", "shared_kv", "foresighter"])
    ap.add_argument("--provider", required=True, help="Local Python module exposing open_dataset(path, split)")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-microbatch", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=2000)
    args = ap.parse_args()
    if args.max_microbatch < 1 or args.save_every < 1:
        ap.error("Microbatch size and checkpoint interval must be positive")
    from torch.nn.parallel import DistributedDataParallel
    import torch.distributed as dist
    from foresighter.qwen import qwen_sft_training as base
    from foresighter.qwen import qwen_post_sft_training as post
    from foresighter.qwen.qwen_sft_execution import OrderedDataset, next_update_end, lr_factor
    config = json.loads((HERE / "configs" / f"{args.arm}.json").read_text())
    config["weights_root"] = str(args.weights)
    runner = post if args.arm == "foresighter" else base
    dataset = OrderedDataset(args.data, "train", args.provider)
    if not len(dataset):
        raise ValueError("Empty input")
    device = base.setup_distributed()
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        model, optimizer, info = runner.initialize(config, config["condition"], device)
        ddp = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
        batch = config["optimizer"]["global_documents_per_update"]
        policy = {"max_microbatch": args.max_microbatch, "slot_limit": config["max_length"]}
        count = dataset.tokens_through(len(dataset))
        current = step = 0
        while current < len(dataset):
            end = next_update_end(current, len(dataset), batch, world)
            seen = dataset.tokens_through(end)
            row = runner.train_update(ddp, optimizer, dataset, list(range(current, end)),
                                      policy, config, device, factor=lr_factor(seen, count))
            current, step = end, step + 1
            state = dict(step=step, cursor=current, tokens=seen)
            if rank == 0:
                base.append_json(args.output / "metrics.jsonl", {**state, **row})
            if step % args.save_every == 0 or current == len(dataset):
                base.save_checkpoint(model, optimizer, args.output, state, info)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
