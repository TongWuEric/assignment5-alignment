from __future__ import annotations

import os
from typing import Any, Callable, Literal

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase



def run_tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    """Tokenize the prompt and output strings, and construct a mask aligned with
    labels that is 1 for response tokens and 0 for other tokens (prompt or padding).

    Args:
        prompt_strs: list[str]
            List of prompt strings.
        output_strs: list[str]
            List of output strings.
        tokenizer: PreTrainedTokenizer
            Tokenizer to use for tokenization.

    Returns:
        dict[str, torch.Tensor].
            Let prompt_and_output_lens be a list containing the lengths of the
            concatenated tokenized prompt and output strings. Then the returned
            dictionary should have the following keys:

            input_ids
                torch.Tensor of shape
                (batch_size, max(prompt_and_output_lens) - 1): the tokenized
                prompt and output strings, with the final token sliced off.
            labels
                torch.Tensor of shape
                (batch_size, max(prompt_and_output_lens) - 1): shifted input
                ids, i.e., the input ids without the first token.
            response_mask
                torch.Tensor of shape
                (batch_size, max(prompt_and_output_lens) - 1): a mask aligned
                with labels, with value 1 where the corresponding label token
                is part of the response and 0 otherwise.
    """
    #第一步要先拼接,不要把prompt和output分开处理，而是拼接到一起之后再进行掩码
    full_sequence_ids = [] #先用list来存储拼接后的token id
    padding_length = 0
    prompt_length_index = [] 
    output_length_index = []
    #since the input is list[str] so len(prompt_strs), each str is a promt!
    for i in range(len(prompt_strs)):
        prompt_ids_i = tokenizer.encode(prompt_strs[i])
        output_ids_i = tokenizer.encode(output_strs[i])
        full_sequence_ids_i = prompt_ids_i + output_ids_i
        full_sequence_ids.append(full_sequence_ids_i)
        #记录prompt和output的长度，方便后续的mask操作
        prompt_length_index.append(len(prompt_ids_i))
        output_length_index.append(len(output_ids_i)+prompt_length_index[i])
        padding_length = max(padding_length, len(full_sequence_ids_i))
    #得到tensor格式的拼接后的结果
    B = len(full_sequence_ids)
    pad_id = tokenizer.pad_token_id  #这个是专门用来补齐padding的token的id
    full = torch.full((B, padding_length), pad_id, dtype=torch.long)
    for i, ids in enumerate(full_sequence_ids):
        full[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    full_sequence_ids = full

    raw_mask = torch.zeros((B,padding_length), dtype=torch.bool)
    for i in range(len(prompt_strs)):
        raw_mask[i, :prompt_length_index[i]] = False #prompt部分为True
        raw_mask[i, prompt_length_index[i]:output_length_index[i]] = True #output部分为True
        raw_mask[i, output_length_index[i]:] = False #padding部分为False

    return {"input_ids": full_sequence_ids[:, :-1], "labels": full_sequence_ids[:, 1:], "response_mask": raw_mask[:, 1:]}

def run_compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    #entropy = -torch.sum(probs * torch.log(probs), dim=-1)
    safe_probs = probs.clamp_min(torch.finfo(probs.dtype).tiny)
    entropy = -(safe_probs * torch.log(safe_probs)).sum(dim=-1)
    return entropy

def run_get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> dict[str, torch.Tensor]:
    """Get per-token conditional log-probabilities (given the previous tokens)
    from a causal language model, and optionally the entropy of the model's
    next-token distribution.

    Args:
        model: PreTrainedModel
            HuggingFace model used for scoring (placed on the correct device
            and in inference mode if gradients should not be computed).
        input_ids: torch.Tensor
            shape (batch_size, sequence_length), concatenated prompt + response
            tokens as produced by your tokenization method.
        labels: torch.Tensor
            shape (batch_size, sequence_length), labels as produced by your
            tokenization method.
        return_token_entropy: bool
            If True, also return per-token entropy.

    Returns:
        dict[str, torch.Tensor].
            "log_probs"
                shape (batch_size, sequence_length), conditional
                log-probabilities log p_(theta)(x_t | x_(<t)).
            "token_entropy"--> it is different from cross entropy
                optional, shape (batch_size, sequence_length), per-token
                entropy for each position (present only if
                return_token_entropy=True).
    """
    # print("!!input_ids: ", input_ids)
    # print("!!labels: ", labels)
    outputs = model(input_ids, return_dict=True)#The output from model is tensor with the predicted unnormalized next-word distribution for each token
    logits = outputs.logits # (batch_size, sequence_length, vocab_size)

    probs = F.log_softmax(logits, dim=-1)
    # print("probs: ", probs)
    labels = labels.unsqueeze(-1) # (batch_size, sequence_length, 1)
    log_probs = torch.gather(probs, dim=-1, index=labels) # (batch_size, sequence_length)
    # print("log_probs: ", log_probs)
    log_probs = log_probs.squeeze(-1) # (batch_size, sequence_length)
    if return_token_entropy:
        entropy = run_compute_entropy(logits)
        return {"log_probs": log_probs, "token_entropy": entropy}
    else:
        return {"log_probs": log_probs}


def run_compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute rewards for a list of rollout responses, along with metadata for
    the reward components.

    Args:
        reward_fn: Callable[[str, str], dict[str, float]]
            Scores the rollout responses against the ground truths, producing
            a dict with keys "reward", "format_reward", and "answer_reward".
        rollout_responses: list[str]
            Rollouts from the policy. The length of this list is
            rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths: list[str]
            The ground truths for the examples. The length of this list is
            rollout_batch_size, because the ground truth for each example is
            repeated group_size times.

    Returns:
        tuple[torch.Tensor, dict[str, float]].
            raw_rewards
                shape (rollout_batch_size,). Unnormalized rewards for each
                rollout response.
            metadata
                Reward statistics to log. At minimum, include the mean total
                and format rewards over the rollout batch.
    """
    if len(rollout_responses) != len(repeated_ground_truths):
        raise ValueError(
            "rollout_responses and repeated_ground_truths must have the same length, "
            f"got {len(rollout_responses)} and {len(repeated_ground_truths)}."
        )

    raw_rewards: list[float] = []
    format_rewards: list[float] = []
    answer_rewards: list[float] = []
    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        reward_dict = reward_fn(response, ground_truth)
        missing_keys = {"reward", "format_reward", "answer_reward"} - set(reward_dict)
        if missing_keys:
            raise KeyError(
                "reward_fn must return keys 'reward', 'format_reward', and 'answer_reward'; "
                f"missing {sorted(missing_keys)}."
            )

        raw_rewards.append(float(reward_dict["reward"]))
        format_rewards.append(float(reward_dict["format_reward"]))
        answer_rewards.append(float(reward_dict["answer_reward"]))

    if raw_rewards:
        mean_total_reward = sum(raw_rewards) / len(raw_rewards)
        mean_format_reward = sum(format_rewards) / len(format_rewards)
        mean_answer_reward = sum(answer_rewards) / len(answer_rewards)
    else:
        mean_total_reward = 0.0
        mean_format_reward = 0.0
        mean_answer_reward = 0.0

    metadata: dict[str, float] = {
        "mean_total_reward": mean_total_reward,
        "mean_format_reward": mean_format_reward,
        "mean_answer_reward": mean_answer_reward,
    }
    return torch.tensor(raw_rewards, dtype=torch.float32), metadata


def run_compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute advantages by applying the requested baseline and normalization
    within each group.

    Args:
        raw_rewards: torch.Tensor
            shape (rollout_batch_size,). Unnormalized rewards for each rollout
            response, where rollout_batch_size = n_prompts_per_rollout_batch *
            group_size.
        group_size: int
            Number of responses per question (group).
        baseline: Literal["mean", "none"]
            For this problem, support mean, which subtracts the per-group mean
            reward. Later, none will mean no baseline subtraction.
        advantage_eps: float
            Small constant to avoid division by zero in normalization.
        advantage_normalizer: Literal["std", "none", "mean"]
            For this problem, support std, which divides by the per-group
            standard deviation. Later, none will mean no normalization and
            mean will mean divide by the per-group mean reward.

    Returns:
        tuple[torch.Tensor, dict[str, float]].
            advantages
                shape (rollout_batch_size,). Group-normalized rewards for each
                rollout response.
            metadata
                your choice of other statistics to log (e.g. mean, std, max/min
                of rewards).
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}.")

    rewards = raw_rewards.reshape(-1)
    if rewards.numel() % group_size != 0:
        raise ValueError(
            "raw_rewards must contain an integer number of groups; "
            f"got {rewards.numel()} elements for group_size={group_size}."
        )

    grouped_rewards = rewards.reshape(-1, group_size)
    group_mean = grouped_rewards.mean(dim=-1, keepdim=True)
    if group_size == 1:
        group_std = torch.zeros_like(group_mean)
    else:
        group_std = grouped_rewards.std(dim=-1, keepdim=True, unbiased=True)

    if baseline == "mean":
        centered_rewards = grouped_rewards - group_mean
    elif baseline == "none":
        centered_rewards = grouped_rewards.clone()
    else:
        raise ValueError(f"Unsupported baseline: {baseline!r}. Expected 'mean' or 'none'.")

    if advantage_normalizer == "std":
        normalized_rewards = centered_rewards / (group_std + advantage_eps)
    elif advantage_normalizer == "mean":
        normalized_rewards = centered_rewards / (group_mean + advantage_eps)
    elif advantage_normalizer == "none":
        normalized_rewards = centered_rewards
    else:
        raise ValueError(
            f"Unsupported advantage_normalizer: {advantage_normalizer!r}. "
            "Expected 'std', 'none', or 'mean'."
        )

    advantages = normalized_rewards.reshape(-1)
    max_adv = float(advantages.max().item()) if advantages.numel() > 0 else 0.0
    min_adv = float(advantages.min().item()) if advantages.numel() > 0 else 0.0
    mean_adv = float(advantages.mean().item()) if advantages.numel() > 0 else 0.0
    std_adv = float(advantages.std(unbiased=False).item()) if advantages.numel() > 0 else 0.0

    metadata: dict[str, float] = {
        "mean_advantage": mean_adv,
        "std_advantage": std_adv,
        "min_advantage": min_adv,
        "max_advantage": max_adv,
    }
    return advantages, metadata


def run_compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the policy-gradient loss at every token, where
    raw_rewards_or_advantages is either the raw reward or an
    already-normalized advantage.

    Args:
        raw_rewards_or_advantages: torch.Tensor
            Shape (batch_size,) or (batch_size, 1), scalar reward/advantage for
            each rollout response.
        policy_log_probs: torch.Tensor
            Shape (batch_size, sequence_length), logprobs for each token.the output from run_get_response_log_probs, which contains the logprobs for promt+response
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none": no importance reweighting; "noclip": apply importance
            reweighting without clipping; "grpo": do PPO/GRPO-style
            token-level reweighting and clipping; "gspo": do GSPO-style
            sequence-level reweighting and clipping.
        old_log_probs: torch.Tensor | None
            Required unless importance_reweighting_method = "none"; shape
            (batch_size, sequence_length).
        cliprange: float | None = None
            Clip parameter epsilon, required when importance_reweighting_method
            is "grpo" or "gspo".
        response_mask: torch.Tensor | None = None
            Optional shape (batch_size, sequence_length) mask over response
            tokens. Required for GSPO implementations that average the
            sequence-level log-ratio over response tokens only.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]].
            per_token_policy_gradient_loss
                Shape (batch_size, sequence_length), the per-token
                policy-gradient loss (to be aggregated across the batch and
                sequence dimensions in the training loop).
            metadata
                Statistics from the underlying loss call, such as
                clip-fraction components.
    """
    if raw_rewards_or_advantages.ndim == 0:
        advantages = raw_rewards_or_advantages.reshape(1).expand(policy_log_probs.shape[0])
    elif raw_rewards_or_advantages.ndim == 1:
        advantages = raw_rewards_or_advantages
    elif raw_rewards_or_advantages.ndim == 2 and raw_rewards_or_advantages.shape[1] == 1:
        advantages = raw_rewards_or_advantages.squeeze(1)
    else:
        raise ValueError(
            "raw_rewards_or_advantages must have shape (batch_size,) or (batch_size, 1), "
            f"got {raw_rewards_or_advantages.shape!r}."
        )

    adv = advantages.view(-1, 1).expand(-1, policy_log_probs.shape[1])

    if importance_reweighting_method == "none":
        loss = -(adv * policy_log_probs)
        metadata = {
            "clip_fraction": torch.zeros_like(policy_log_probs, dtype=torch.float32),
            "ratio": torch.ones_like(policy_log_probs, dtype=torch.float32),
        }
        return loss, metadata

    if old_log_probs is None:
        raise ValueError("old_log_probs must be provided when importance_reweighting_method != 'none'.")
    #since the input is log prob so it use exp to transfer back to do ratio
    #for GRPO, this ratio contains each token ratio for promt+response. masking for response loss is done in run_aggregate_loss_across_microbatch
    ratio = torch.exp(policy_log_probs - old_log_probs)

    if importance_reweighting_method == "noclip":
        loss = -(adv * ratio)
        metadata = {
            "clip_fraction": torch.zeros_like(policy_log_probs, dtype=torch.float32),
            "ratio": ratio.detach(),
        }
        return loss, metadata

    if cliprange is None:
        raise ValueError("cliprange is required for grpo or gspo.")

    if importance_reweighting_method == "grpo":
        clipped = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
        loss = -(adv * torch.minimum(ratio, clipped))
        metadata = {
            "clip_fraction": ((ratio < 1.0 - cliprange) | (ratio > 1.0 + cliprange)).to(torch.float32),
            "ratio": ratio.detach(),
        }
        return loss, metadata

    if importance_reweighting_method == "gspo":
        mask = torch.ones_like(policy_log_probs, dtype=torch.bool) if response_mask is None else response_mask.bool()
        seq_log_ratio = ((policy_log_probs - old_log_probs) * mask.to(policy_log_probs.dtype)).sum(dim=-1)
        seq_log_ratio = seq_log_ratio / mask.sum(dim=-1).clamp_min(1).to(policy_log_probs.dtype)
        seq_ratio = torch.exp(seq_log_ratio)
        clipped = torch.clamp(seq_ratio, 1.0 - cliprange, 1.0 + cliprange)
        loss = -(advantages.view(-1, 1) * torch.minimum(seq_ratio, clipped).view(-1, 1)).expand(-1, policy_log_probs.shape[1])
        metadata = {
            "clip_fraction": ((seq_ratio < 1.0 - cliprange) | (seq_ratio > 1.0 + cliprange)).to(torch.float32).view(-1, 1).expand(-1, policy_log_probs.shape[1]),
            "ratio": seq_ratio.view(-1, 1).expand(-1, policy_log_probs.shape[1]),
        }
        return loss, metadata

    raise ValueError(
        f"Unsupported importance_reweighting_method: {importance_reweighting_method!r}."
    )


def run_aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """Aggregate the per-token policy-gradient loss according to the response
    mask and loss-normalization strategy.

    Args:
        per_token_policy_gradient_loss: torch.Tensor
            Shape (batch_size, sequence_length), the per-token policy-gradient
            loss (to be aggregated across the batch and sequence dimensions in
            the training loop).
        mask
            torch.Tensor of shape (batch_size, sequence_length) denoting which
            positions should be included in the loss.
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence": average loss over each sequence, then average over
            sequences; "constant": normalize total loss by a constant.
        normalization_constant: int | None = None
            The constant to divide total loss by; required if
            loss_normalization = "constant".

    Returns:
        loss: torch.Tensor
            A scalar containing the average loss. Make sure you can later call
            backward on this loss.
    """
    if per_token_policy_gradient_loss.shape != mask.shape:
        raise ValueError(
            "per_token_policy_gradient_loss and mask must have the same shape; "
            f"got {per_token_policy_gradient_loss.shape!r} and {mask.shape!r}."
        )

    mask = mask.to(dtype=torch.bool)
    masked_loss = per_token_policy_gradient_loss * mask.to(per_token_policy_gradient_loss.dtype)

    if loss_normalization == "sequence":
        seq_lengths = mask.sum(dim=-1).clamp_min(1).to(masked_loss.dtype)
        per_sequence_loss = masked_loss.sum(dim=-1) / seq_lengths
        return per_sequence_loss.mean()

    if loss_normalization == "constant":
        if normalization_constant is None:
            raise ValueError("normalization_constant is required when loss_normalization == 'constant'.")
        return masked_loss.sum() / normalization_constant

    raise ValueError(
        "Unsupported loss_normalization: "
        f"{loss_normalization!r}. Expected 'sequence' or 'constant'."
    )

#https://github.com/Asunazzz123/learning-code/blob/49e845595468d4d40a54a51144d6137a00ae09b6/learning_code/CS336/assignment5-alignment/cs336_alignment/grpo.py#L474
def run_grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Execute forward-and-backward passes, with gradient_accumulation_steps
    microbatches.

    Args:
        model: PreTrainedModel
            HuggingFace model to train.
        tokenizer: PreTrainedTokenizer
            Tokenizer to use for tokenization.
        optimizer: Optimizer
            Optimizer for the model.
        gradient_accumulation_steps: int
            Number of microbatches per optimizer step.
        max_grad_norm: float | None
            If not None, clip the gradient norm to this value before calling
            optimizer.step().
        reward_fn: Callable[[str, str], dict[str, float]]
            Scores the rollout responses against the ground truths, producing
            a dict with keys "reward", "format_reward", and "answer_reward".
        repeated_prompts: list[str]
            The prompts for the examples. The length of this list is
            rollout_batch_size, because the prompt for each example is repeated
            group_size times.
        rollout_responses: list[str]
            Rollouts from the policy. The length of this list is
            rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths: list[str]
            The ground truths for the examples. The length of this list is
            rollout_batch_size, because the ground truth for each example is
            repeated group_size times.
        group_size: int
            Number of responses per question (group).
        baseline: Literal["mean", "none"]
            If mean, subtract the per-group mean reward; if none, do nothing.
        advantage_eps: float
            Small constant to avoid division by zero in normalization.
        advantage_normalizer: Literal["std", "none", "mean"]
            If std, divide by the per-group standard deviation; if none, do
            nothing; if mean, divide by the per-group mean reward.
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none": no importance reweighting; "noclip": apply importance
            reweighting without clipping; "grpo": do PPO/GRPO-style token-level
            reweighting and clipping; "gspo": do GSPO-style sequence-level
            reweighting and clipping.
        old_log_probs: torch.Tensor | None
            Required unless importance_reweighting_method = "none"; shape
            (batch_size, sequence_length).
        cliprange: float | None = None
            Clip parameter epsilon, required when importance_reweighting_method
            is "grpo" or "gspo".
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence": average loss over each sequence, then average over
            sequences; "constant": normalize total loss by a constant (fixed
            for all of training).
        normalization_constant: int | None = None
            The constant to divide total loss by; required if
            loss_normalization = "constant".

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]].
            loss
                scalar tensor. The batch loss, adjusted for gradient
                accumulation. We return this so we can log it.
            metadata
                Dict with metadata from the underlying loss call, gradient norm
                before clipping, and any other statistics you might want to log.
    """
    metadata = {}
    # 1. 对整个 rollout batch 打分，得到每条回答的原始奖励
    raw_rewards, metadata_step1 = run_compute_rollout_rewards(
        reward_fn=reward_fn,
        rollout_responses=rollout_responses,
        repeated_ground_truths=repeated_ground_truths
    )

    # 2. 按题目分组计算 advantages，在划分 microbatch 前完成组内比较
    advantages , metadata_step2 = run_compute_group_normalized_rewards(
        raw_rewards=raw_rewards,
        group_size=group_size,
        baseline=baseline,
        advantage_eps=advantage_eps,
        advantage_normalizer=advantage_normalizer
    )
    # advantages 作为固定训练信号，放到模型所在设备
    device = next(model.parameters()).device
    advantages = advantages.detach().to(device=device)

    # print("!!!repeated_prompts: ", repeated_prompts)
    # print("!!!rollout_responses: ", rollout_responses)
    # 3. 对 prompt 和回答 Tokenize，构造输入、标签和回答 mask
    tokenized = run_tokenize_prompt_and_output(
        prompt_strs=repeated_prompts,
        output_strs=rollout_responses,
        tokenizer=tokenizer
    )

    # 将训练张量移到模型所在设备，旧策略 log_probs 不参与反向传播
    input_ids = tokenized["input_ids"].to(device=device)
    labels = tokenized["labels"].to(device=device)
    response_mask = tokenized["response_mask"].to(device=device)
    if old_log_probs is not None:
        old_log_probs = old_log_probs.detach().to(device=device)
    # 4. 根据梯度累积步数，将 batch 划分为等大小的 microbatch
    batch_size = input_ids.shape[0]

    assert gradient_accumulation_steps > 0
    assert batch_size > 0
    assert batch_size % gradient_accumulation_steps == 0

    microbatch_size = batch_size // gradient_accumulation_steps

    # 5. 清空旧梯度，初始化累计 loss，并融合奖励和优势的 metadata
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device)
    entropy_sum = torch.zeros((), device=device)
    response_tokens = response_mask.sum()
    if torch.any(response_mask.sum(dim=1) == 0):
        raise ValueError("每条回答必须至少包含一个有效 token")
    metadata |= metadata_step1
    metadata |= metadata_step2

    # 6. 对各个 microbatch 分别前向和反向传播，累积梯度(这样做的核心目的是在不增大单次显存占用的情况下，模拟一个更大的 effective batch。)
    for start in range(0,batch_size,microbatch_size):
        end = start + microbatch_size
        # 6.1 切片当前 microbatch，计算每个目标 token 的 log_probs
        result = run_get_response_log_probs(
            model=model,
            input_ids=input_ids[start:end],
            labels=labels[start:end],
            return_token_entropy=True,
        )
        entropy_sum += (
            result["token_entropy"].detach() * response_mask[start:end]
        ).sum()
        # 6.2 同步切片 advantages、旧策略 log_probs 和 mask，计算逐 token 损失
        per_token_loss, metadata_step3 = run_compute_policy_gradient_loss(
            raw_rewards_or_advantages=advantages[start:end],
            policy_log_probs=result["log_probs"],
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=(
                old_log_probs[start:end] if old_log_probs is not None else None
            ),
            cliprange=cliprange,
            response_mask=response_mask[start:end],
        )
        # 6.3 用回答 mask 筛选有效 token，将损失聚合为标量
        loss = run_aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss=per_token_loss,
            mask=response_mask[start:end],
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )

        # sequence 模式按累积步数缩放；constant 模式已使用完整 batch 的固定分母
        if loss_normalization == "sequence":
            loss = loss / gradient_accumulation_steps

        # 6.4 累积梯度，循环内不清空梯度，也不更新参数
        loss.backward()
        # 6.5 累加用于日志的 loss，取各 microbatch 统计量的平均值
        total_loss = total_loss + loss.detach()#it tells PyTorch: “I want the value, but I do not want gradient tracking for this tensor.”
        for key, value in metadata_step3.items():
            metadata[key] = metadata.get(key, 0) + value.detach() / gradient_accumulation_steps

    metadata["token_entropy"] = entropy_sum / response_tokens
    metadata["response_tokens"] = response_tokens.detach()
    # 7. 所有梯度累积完成后统一裁剪，并记录裁剪前的梯度范数
    if max_grad_norm is not None:
        metadata["grad_norm"] = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=max_grad_norm
        ).detach()

    # 8. 更新一次模型参数，清空梯度，为下一次训练步做准备
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    # 9. 返回完整 batch 的累计 loss 和 metadata
    return total_loss, metadata

"""
The below adapters are used in the optional 
RLHF / safety part of the Alignment assignment.
"""


def get_packed_sft_dataset(
    tokenizer: PreTrainedTokenizerBase,
    dataset_path: str | os.PathLike,
    seq_length: int,
    shuffle: bool,
) -> Dataset:
    """
    Given a tokenizer and a path to a dataset with instruction-tuning examples,
    construct a PyTorch Dataset for language modeling. The examples should be
    packed, i.e., all sequences in the dataset are of a constant length (`seq_length`).

    Args:
        tokenizer: transformers.PreTrainedTokenizerBase
            Transformers tokenizer to use in tokenizing and encoding text.
        dataset_path: str
            Path to file with instruction-tuning examples.
        seq_length: int
            Number of tokens to include in each example.
        shuffle: bool
            If true, shuffle the documents before packing them into examples.

    Returns:
        PyTorch Dataset for language modeling. Each example in this dataset is a dictionary of
        with keys "input_ids" and "labels" (both tensors of shape (seq_length, )).
        "input_ids" contains the token IDs for the language modeling inputs, and "labels" contains
        the token IDs for the language modeling labels.
    """
    raise NotImplementedError


def run_iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
):
    """
    Given a PyTorch Dataset, return an iterable over batches of size `batch_size`.
    Iterating through the returned iterable should constitute one epoch over the Dataset.

    Args:
        dataset: Dataset
            Dataset to emit batches from.
        batch_size: int
            Number of examples to include per batch.
        shuffle: bool
            If true, shuffle examples before batching them.

    Returns:
        Iterable over batches, where each batch has size `batch_size`.
    """
    raise NotImplementedError


def run_parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str,
) -> str | None:
    """
    Given an MMLU example and a model output, parse the model output into a
    predicted option letter (i.e., 'A', 'B', 'C', or 'D'). If the model output
    cannot be parsed into a prediction option letter, return None.

    mmlu_example: dict[str, Any]
        Dictionary with an MMLU example. Contains the following keys:
        - "subject": str with the subject of the question.
        - "question": str with the text of the question.
        - "options": list[str] with the four answer options (in order).
                     The first option refers to letter "A", the second to "B", etc.
        - "answer": str with the option of the correct answer (e.g., "A")
    model_output: str
        str with the model's output to the MMLU example.

    Returns:
        str (one of "A", "B", "C", or "D") if the model output can be parsed into a prediction,
        else None.
    """
    raise NotImplementedError


def run_parse_gsm8k_response(
    model_output: str,
) -> str | None:
    """
    Given a GSM8K model output, parse the model output into a predicted numeric answer by
    taking the last number that occurs in the output.

    model_output: str
        str with the model's output to a GSM8K example.

    Returns:
        str with the predicted numeric answer if the model output can be parsed into a prediction,
        else None.
    """
    raise NotImplementedError


def run_compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    """
    Given two language models (`lm`, and the "reference model" `lm_ref`),
    their tokenizer, the DPO beta hyperparameter, a prompt and a pair
    of responses to the prompt, computes the value of the DPO loss for this example.

    lm: torch.nn.Module
        Language model being trained.
    lm_ref: torch.nn.Module
        Reference language model.
    tokenizer: PreTrainedTokenizerBase
        Tokenizer for both language models.
    beta: float
        DPO beta hyperparameter.
    prompt: str
        Prompt for this instance of preference pair.
    response_chosen: str
        Preferred response to the prompt.
    response_rejected: str
        Rejected response to the prompt.

    Returns:
        torch.Tensor with the DPO loss for this example.
    """
    raise NotImplementedError
